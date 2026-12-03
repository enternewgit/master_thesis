-- neurobeet experiment database. Design: docs/db/design.md
-- Runs once, on the first start of an empty postgres volume
-- (/docker-entrypoint-initdb.d). For later changes add 002_*.sql and apply it by hand.

-- Show timestamptz in Japan time in every client (psql, pandas, backend).
ALTER DATABASE neurobeet SET timezone TO 'Asia/Tokyo';
SET timezone TO 'Asia/Tokyo';

CREATE TABLE participants (
    id          serial PRIMARY KEY,
    code        text NOT NULL UNIQUE,                 -- pseudonym, e.g. P01 (no names in the DB)
    attributes  jsonb NOT NULL DEFAULT '{}'::jsonb,   -- free-form: age group, handedness, music training...
    memo        text,
    created_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE emotion_models (
    id              serial PRIMARY KEY,
    weights_sha256  text NOT NULL UNIQUE,             -- hash over weights + stats + preprocess config
    name            text NOT NULL,
    architecture    text NOT NULL,
    files           jsonb NOT NULL,                   -- {file name: sha256}
    preprocess      jsonb NOT NULL,                   -- eeg_preprocess.PreprocessConfig.to_dict()
    metrics         jsonb,                            -- cross-validation results (training_meta.json)
    code_version    text,
    notes           text,
    registered_at   timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE sessions (
    id               uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    participant_id   int REFERENCES participants(id),
    is_test          boolean NOT NULL DEFAULT false,
    condition        text,                            -- experimental condition (free text for now)
    generation_mode  text NOT NULL CHECK (generation_mode IN ('live', 'feedback')),
    music_model      text NOT NULL,
    online_model_id  int NOT NULL REFERENCES emotion_models(id),
    seed             bigint,
    init_target_v    real,
    init_target_a    real,
    init_alpha       real,
    config           jsonb NOT NULL DEFAULT '{}'::jsonb,
    status           text NOT NULL DEFAULT 'running' CHECK (status IN ('running', 'completed', 'aborted')),
    started_at       timestamptz NOT NULL DEFAULT now(),  -- wall-clock time of offset_ms = 0
    ended_at         timestamptz,
    client_t0_ms     double precision,                -- browser performance.now() at session start
    muse_t0_ms       double precision,                -- muse-js timestamp at session start
    memo             text
);
-- MRT2 keeps one global generation state: at most one running session at a time.
CREATE UNIQUE INDEX sessions_one_running ON sessions ((true)) WHERE status = 'running';
CREATE INDEX sessions_participant ON sessions (participant_id);

CREATE TABLE eeg_recordings (
    id             serial PRIMARY KEY,
    recording_id   text NOT NULL UNIQUE,              -- folder name under data/eeg/
    session_id     uuid REFERENCES sessions(id),      -- NULL for recordings outside a session
    path           text NOT NULL,                     -- relative to data/
    fs             int NOT NULL,
    channels       text[] NOT NULL,
    n_samples      bigint,
    n_gaps         int,
    first_muse_ts  double precision,
    last_muse_ts   double precision,
    started_at     timestamptz NOT NULL DEFAULT now(),
    ended_at       timestamptz
);
CREATE INDEX eeg_recordings_session ON eeg_recordings (session_id);

CREATE TABLE va_estimates (
    id                 bigserial PRIMARY KEY,
    session_id         uuid NOT NULL REFERENCES sessions(id),
    model_id           int NOT NULL REFERENCES emotion_models(id),
    kind               text NOT NULL CHECK (kind IN ('online', 'offline')),
    offset_ms          double precision NOT NULL,     -- end of the window(s), since session start
    valence            real NOT NULL,                 -- P(high), mean over n_windows
    arousal            real NOT NULL,
    valence_smoothed   real,                          -- value passed to music generation (online)
    arousal_smoothed   real,
    n_windows          smallint,
    recording_id       text REFERENCES eeg_recordings(recording_id),
    window_end_sample  bigint,                        -- sample index in the recording
    UNIQUE (session_id, model_id, kind, offset_ms)
);
CREATE INDEX va_estimates_session_time ON va_estimates (session_id, kind, offset_ms);

CREATE TABLE audio_files (
    id           bigserial PRIMARY KEY,
    session_id   uuid NOT NULL REFERENCES sessions(id),
    path         text NOT NULL,                       -- relative to data/
    format       text NOT NULL,
    sample_rate  int NOT NULL,
    channels     smallint NOT NULL,
    duration_ms  double precision
);
CREATE INDEX audio_files_session ON audio_files (session_id);

CREATE TABLE music_segments (
    id                    bigserial PRIMARY KEY,
    session_id            uuid NOT NULL REFERENCES sessions(id),
    seq                   int NOT NULL,
    current_v             real,
    current_a             real,
    target_v              real,
    target_a              real,
    alpha                 real,
    next_v                real,
    next_a                real,
    prompt                text NOT NULL,
    prompt_params         jsonb,                      -- {bpm, key, dynamics, instruments, texture}
    audio_file_id         bigint REFERENCES audio_files(id),
    audio_start_ms        double precision,           -- span inside the audio file
    audio_end_ms          double precision,
    play_start_offset_ms  double precision,           -- when the participant started hearing it
    play_end_offset_ms    double precision,
    requested_offset_ms   double precision,
    gen_ms                real,
    reset                 boolean,
    audio_features        jsonb,
    UNIQUE (session_id, seq)
);

CREATE TABLE events (
    id          bigserial PRIMARY KEY,
    session_id  uuid NOT NULL REFERENCES sessions(id),
    offset_ms   double precision NOT NULL,
    type        text NOT NULL,                        -- start, stop, target_change, playback, error, note...
    payload     jsonb NOT NULL DEFAULT '{}'::jsonb,
    created_at  timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX events_session_time ON events (session_id, offset_ms);

CREATE TABLE ratings (                                -- subjective ratings (not collected yet)
    id          bigserial PRIMARY KEY,
    session_id  uuid NOT NULL REFERENCES sessions(id),
    timing      text NOT NULL CHECK (timing IN ('pre', 'post', 'during')),
    offset_ms   double precision,
    valence     real,
    arousal     real,
    dominance   real,
    extra       jsonb NOT NULL DEFAULT '{}'::jsonb
);
