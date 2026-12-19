-- One copy of this schema lives in each world's database (kooknet, braintrust).
CREATE TABLE IF NOT EXISTS personas (
    id          SERIAL PRIMARY KEY,
    handle      TEXT UNIQUE NOT NULL,
    name        TEXT NOT NULL,
    sheet       JSONB NOT NULL DEFAULT '{}',
    is_human    BOOLEAN NOT NULL DEFAULT FALSE,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS runs (
    id          SERIAL PRIMARY KEY,
    model       TEXT NOT NULL,
    reasoning   TEXT,
    note        TEXT,
    started_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS events (
    id          SERIAL PRIMARY KEY,
    text        TEXT NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS posts (
    id                BIGSERIAL PRIMARY KEY,
    persona_id        INT NOT NULL REFERENCES personas(id),
    parent_id         BIGINT REFERENCES posts(id),
    text              TEXT NOT NULL,
    run_id            INT REFERENCES runs(id),
    model             TEXT,
    seconds           REAL,
    prompt_tokens     INT,
    completion_tokens INT,
    cost              NUMERIC(12, 6),
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS posts_created_idx ON posts (created_at DESC);
CREATE INDEX IF NOT EXISTS posts_parent_idx ON posts (parent_id);

CREATE TABLE IF NOT EXISTS reactions (
    post_id     BIGINT NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
    persona_id  INT NOT NULL REFERENCES personas(id),
    kind        TEXT NOT NULL,          -- like / up / down / repost
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (post_id, persona_id, kind)
);

CREATE TABLE IF NOT EXISTS follows (
    follower    INT NOT NULL REFERENCES personas(id),
    followee    INT NOT NULL REFERENCES personas(id),
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (follower, followee)
);

-- Photos: decided and described at post time, rendered later by the GPU image queue.
ALTER TABLE posts ADD COLUMN IF NOT EXISTS image_prompt TEXT;
ALTER TABLE posts ADD COLUMN IF NOT EXISTS image_style TEXT;      -- phone / evidence
ALTER TABLE posts ADD COLUMN IF NOT EXISTS image_path TEXT;       -- set when rendered
ALTER TABLE posts ADD COLUMN IF NOT EXISTS image_status TEXT;     -- pending / done / failed

-- Rendered photos, stored in the database for now (simple: no shared folders between machines).
-- One row per (post, variant): sdxl / flux2-klein, so engines can be compared side by side.
CREATE TABLE IF NOT EXISTS images (
    post_id     BIGINT NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
    variant     TEXT NOT NULL DEFAULT 'sdxl',
    mime        TEXT NOT NULL,
    data        BYTEA NOT NULL,
    model       TEXT,
    seconds     REAL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (post_id, variant)
);
ALTER TABLE images ADD COLUMN IF NOT EXISTS variant TEXT NOT NULL DEFAULT 'sdxl';

-- Portrait candidates per persona; one approved portrait becomes the avatar.
CREATE TABLE IF NOT EXISTS portraits (
    id          SERIAL PRIMARY KEY,
    persona_id  INT NOT NULL REFERENCES personas(id) ON DELETE CASCADE,
    seed        BIGINT NOT NULL,
    prompt      TEXT NOT NULL,
    negative    TEXT,
    checkpoint  TEXT,
    workflow    JSONB,
    mime        TEXT NOT NULL,
    data        BYTEA NOT NULL,
    approved    BOOLEAN NOT NULL DEFAULT FALSE,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS portraits_persona_idx ON portraits (persona_id);

-- The town paper: one article a day (social/herald.py), photos rendered by the GPU queue.
CREATE TABLE IF NOT EXISTS articles (
    id                 BIGSERIAL PRIMARY KEY,
    edition            DATE NOT NULL,
    section            TEXT NOT NULL,
    headline           TEXT NOT NULL,
    dek                TEXT,
    body               TEXT NOT NULL,              -- paragraphs separated by blank lines
    byline             TEXT NOT NULL,              -- as printed ("Hannah Szabo, Herald Staff")
    byline_persona_id  INT REFERENCES personas(id),
    words              INT,
    assignment         JSONB,                      -- what the assignment desk picked and why
    model              TEXT,
    cost               NUMERIC(12, 6),
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS articles_edition_idx ON articles (edition DESC);

CREATE TABLE IF NOT EXISTS article_photos (
    id          BIGSERIAL PRIMARY KEY,
    article_id  BIGINT NOT NULL REFERENCES articles(id) ON DELETE CASCADE,
    position    INT NOT NULL DEFAULT 0,            -- 0 = lead photo at the top
    prompt      TEXT NOT NULL,
    style       TEXT NOT NULL DEFAULT 'staff',     -- staff / archive / submitted
    caption     TEXT,
    credit      TEXT,
    status      TEXT NOT NULL DEFAULT 'pending',   -- pending / rendering / done / failed
    mime        TEXT,
    data        BYTEA,
    model       TEXT,
    seconds     REAL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS article_photos_article_idx ON article_photos (article_id, position);

-- A feed post can link to an article (the Herald's promo post).
ALTER TABLE posts ADD COLUMN IF NOT EXISTS article_id BIGINT REFERENCES articles(id) ON DELETE SET NULL;

-- Wire desk (social/wire.py, Brain Trust): one row per news story, briefed from RSS feeds.
-- status: ready (waiting to be posted) / posted / skipped (on the skip list; kept so it isn't picked again).
CREATE TABLE IF NOT EXISTS news_items (
    id          BIGSERIAL PRIMARY KEY,
    edition     DATE NOT NULL,
    desk        TEXT,                               -- news / tech / science / ai / graphics / hardware / games / web / sims / design
    headline    TEXT NOT NULL,
    brief       TEXT NOT NULL DEFAULT '',
    question    TEXT,
    topics      JSONB,
    sources     JSONB NOT NULL DEFAULT '[]',        -- [{name, url, title, feed}]
    url         TEXT NOT NULL,                      -- the link card's target
    lead        TEXT,                               -- handle of the persona who posts it
    reactors    JSONB,                              -- handles tagged to reply
    score       REAL,
    model       TEXT,
    status      TEXT NOT NULL DEFAULT 'ready',
    posted_at   TIMESTAMPTZ,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS news_items_edition_idx ON news_items (edition DESC);

-- A feed post can share a wire story (shown with a link card).
ALTER TABLE posts ADD COLUMN IF NOT EXISTS news_id BIGINT REFERENCES news_items(id) ON DELETE SET NULL;
