-- Phase 1 migration parity: persist mode, country flag, and sync timestamp on commerce D1 items.
ALTER TABLE items ADD COLUMN "mode" TEXT DEFAULT 'commerce';
ALTER TABLE items ADD COLUMN "flag" TEXT DEFAULT '';
ALTER TABLE items ADD COLUMN "synced_at" INTEGER DEFAULT 0;
