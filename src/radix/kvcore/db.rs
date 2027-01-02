//! Single embedded SQLite metadata store (rusqlite, bundled SQLite).
//!
//! SQLite is authoritative for durable disk records, byte totals, the
//! eviction index (`state, seq`) and bounded drop graves. Payloads stay as
//! plain content-addressed files; the DB never stores KiB-MiB KV blobs.
//!
//! Write protocol: payload temp write -> fsync -> rename, then one
//! `BEGIN IMMEDIATE` transaction upserts the durable row (plus victim row
//! deletes, totals recomputation and grave entries). Eviction deletes the row
//! transactionally, commits, then best-effort unlinks the file; orphan files
//! are swept at startup. `Writing` rows only model reserved writes; startup
//! discards any left over from a crash.

use super::keys::BlockKey;
use super::records::{
    DiskPhase, DropReason, Grave, RecordKey, RecordKind, SnapTier,
};
use anyhow::{bail, Context, Result};
use rusqlite::{params, Connection, OptionalExtension, TransactionBehavior};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

pub const SCHEMA_VERSION: i64 = 1;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PersistedRow {
    pub kind: RecordKind,
    pub hash: BlockKey,
    pub parent: Option<BlockKey>,
    pub anchor: Option<BlockKey>,
    pub block_idx: u32,
    pub block_len: u16,
    pub token_end: usize,
    pub lineage: String,
    pub tier: Option<SnapTier>,
    pub bytes: u64,
    pub phase: DiskPhase,
    pub generation: u64,
    pub seq: u64,
    pub crc32: u32,
    pub hits: u64,
    pub range_start: u32,
    pub range_end: u32,
    pub closure_mask: u32,
}

type RecordRow = (i64, Option<Vec<u8>>, i64, i64, i64, i64);

impl PersistedRow {
    pub fn key(&self) -> RecordKey {
        RecordKey::new(self.kind, self.hash)
    }
}

#[derive(Clone, Debug, Default)]
pub struct DbSnapshot {
    pub rows: Vec<PersistedRow>,
    pub snap_tail_deps: Vec<(BlockKey, BlockKey)>,
    /// Complete tail-dependency manifest recorded at snapshot admission/attach
    /// (independent of the row-per-dependency `snap_tail_deps` table so a
    /// deleted dependency row is detected as an incomplete closure).
    pub snap_tail_manifests: BTreeMap<BlockKey, Vec<BlockKey>>,
    /// Durable canonical closure metadata per snapshot (immutable key/anchor/
    /// range/token_end bindings for every expected tail dependency).
    pub snap_closures: BTreeMap<BlockKey, Vec<super::closure::ClosureEntry>>,
    pub graves: Vec<Grave>,
    pub used_bytes: u64,
    pub reserved_bytes: u64,
}

pub struct MetaDb {
    conn: Connection,
}

impl MetaDb {
    /// Open (or create) the namespace DB. Enforces WAL + synchronous=FULL and
    /// rejects a namespace fingerprint mismatch.
    pub fn open(path: &Path, namespace_fp: u128) -> Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("creating DB directory {}", parent.display()))?;
        }
        let conn = Connection::open(path)
            .with_context(|| format!("opening SQLite metadata DB {}", path.display()))?;
        let db = Self::from_conn(conn, namespace_fp)?;
        Ok(db)
    }

    pub fn open_in_memory(namespace_fp: u128) -> Result<Self> {
        let conn = Connection::open_in_memory().context("opening in-memory SQLite")?;
        Self::from_conn(conn, namespace_fp)
    }

    fn from_conn(conn: Connection, namespace_fp: u128) -> Result<Self> {
        conn.busy_timeout(std::time::Duration::from_millis(5000))?;
        // WAL requires a file DB; memory DB ignores/accepts it harmlessly.
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "FULL")?;
        conn.pragma_update(None, "foreign_keys", "ON")?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value BLOB NOT NULL);
             CREATE TABLE IF NOT EXISTS records (
               kind INTEGER NOT NULL,
               hash BLOB NOT NULL,
               parent BLOB,
               anchor BLOB,
               block_idx INTEGER NOT NULL,
               block_len INTEGER NOT NULL,
               token_end INTEGER NOT NULL,
               lineage TEXT NOT NULL,
               tier INTEGER,
               bytes INTEGER NOT NULL,
               state INTEGER NOT NULL,
               generation INTEGER NOT NULL,
               seq INTEGER NOT NULL,
               crc INTEGER NOT NULL,
               hits INTEGER NOT NULL,
               range_start INTEGER NOT NULL,
               range_end INTEGER NOT NULL,
               closure_mask INTEGER NOT NULL DEFAULT 0,
               PRIMARY KEY (kind, hash)
             );
             CREATE INDEX IF NOT EXISTS idx_records_evict
               ON records(state, seq);
             CREATE TABLE IF NOT EXISTS snap_tail_deps (
               snap BLOB NOT NULL,
               tail BLOB NOT NULL,
               PRIMARY KEY (snap, tail)
             );
             CREATE TABLE IF NOT EXISTS snap_tail_manifest (
               snap BLOB PRIMARY KEY,
               deps BLOB NOT NULL
             );
             CREATE TABLE IF NOT EXISTS snap_closure_manifest (
               snap BLOB PRIMARY KEY,
               entries BLOB NOT NULL
             );
             CREATE TABLE IF NOT EXISTS graves (
               kind INTEGER NOT NULL,
               hash BLOB NOT NULL,
               reason INTEGER NOT NULL,
               block_idx INTEGER NOT NULL,
               token_end INTEGER NOT NULL,
               lineage TEXT NOT NULL,
               seq INTEGER NOT NULL,
               PRIMARY KEY (kind, hash)
             );
             CREATE INDEX IF NOT EXISTS idx_graves_seq ON graves(seq);
             CREATE TABLE IF NOT EXISTS totals (
               id INTEGER PRIMARY KEY CHECK (id = 1),
               used_bytes INTEGER NOT NULL,
               reserved_bytes INTEGER NOT NULL
             );",
        )?;
        let has_mask: bool = {
            let mut stmt = conn.prepare("PRAGMA table_info(records)")?;
            let names = stmt
                .query_map([], |r| r.get::<_, String>(1))?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            names.iter().any(|n| n == "closure_mask")
        };
        if !has_mask {
            conn.execute(
                "ALTER TABLE records ADD COLUMN closure_mask INTEGER NOT NULL DEFAULT 0",
                [],
            )?;
        }
        let fp_bytes = namespace_fp.to_le_bytes();
        let existing: Option<Vec<u8>> = conn
            .query_row(
                "SELECT value FROM meta WHERE key = 'namespace_fp'",
                [],
                |r| r.get(0),
            )
            .optional()?;
        match existing {
            Some(v) if v.as_slice() != fp_bytes.as_slice() => {
                bail!("namespace fingerprint mismatch in metadata DB");
            }
            Some(_) => {}
            None => {
                conn.execute(
                    "INSERT INTO meta(key, value) VALUES ('namespace_fp', ?1)",
                    params![fp_bytes.as_slice()],
                )?;
            }
        }
        let ver: Option<Vec<u8>> = conn
            .query_row(
                "SELECT value FROM meta WHERE key = 'schema_version'",
                [],
                |r| r.get(0),
            )
            .optional()?;
        match ver {
            Some(v) => {
                if v.len() != 8 || i64::from_le_bytes(v.try_into().unwrap()) != SCHEMA_VERSION {
                    bail!("unsupported metadata schema version");
                }
            }
            None => {
                conn.execute(
                    "INSERT INTO meta(key, value) VALUES ('schema_version', ?1)",
                    params![SCHEMA_VERSION.to_le_bytes().as_slice()],
                )?;
            }
        }
        conn.execute(
            "INSERT OR IGNORE INTO totals(id, used_bytes, reserved_bytes) VALUES (1, 0, 0)",
            [],
        )?;
        Ok(Self { conn })
    }

    /// Flush committed WAL frames into the main DB file before the
    /// connection is dropped at shutdown, so a clean exit leaves no
    /// `-wal` sidecar depending on SQLite's close-time checkpoint.
    /// `TRUNCATE` also resets the WAL file for the next open. Errors are
    /// best-effort: `synchronous=FULL` already made every commit durable.
    pub fn checkpoint_truncate(&mut self) -> Result<()> {
        self.conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);")?;
        Ok(())
    }

    #[cfg(test)]
    pub fn conn(&self) -> &Connection {
        &self.conn
    }

    pub fn load_snapshot(&self) -> Result<DbSnapshot> {
        let mut rows = Vec::new();
        {
            let mut stmt = self.conn.prepare(
                "SELECT kind, hash, parent, anchor, block_idx, block_len, token_end, lineage, tier,
                        bytes, state, generation, seq, crc, hits, range_start, range_end, closure_mask
                 FROM records ORDER BY kind ASC, hash ASC",
            )?;
            let mapped = stmt.query_map([], |r| {
                let kind_i: i64 = r.get(0)?;
                let hash_b: Vec<u8> = r.get(1)?;
                let parent_b: Option<Vec<u8>> = r.get(2)?;
                let anchor_b: Option<Vec<u8>> = r.get(3)?;
                Ok((
                    kind_i,
                    hash_b,
                    parent_b,
                    anchor_b,
                    r.get::<_, i64>(4)?,
                    r.get::<_, i64>(5)?,
                    r.get::<_, i64>(6)?,
                    r.get::<_, String>(7)?,
                    r.get::<_, Option<i64>>(8)?,
                    r.get::<_, i64>(9)?,
                    r.get::<_, i64>(10)?,
                    r.get::<_, i64>(11)?,
                    r.get::<_, i64>(12)?,
                    r.get::<_, i64>(13)?,
                    r.get::<_, i64>(14)?,
                    r.get::<_, i64>(15)?,
                    r.get::<_, i64>(16)?,
                    r.get::<_, i64>(17)?,
                ))
            })?;
            for item in mapped {
                let (
                    kind_i,
                    hash_b,
                    parent_b,
                    anchor_b,
                    block_idx,
                    block_len,
                    token_end,
                    lineage,
                    tier_i,
                    bytes,
                    state_i,
                    generation,
                    seq,
                    crc,
                    hits,
                    range_start,
                    range_end,
                    closure_mask,
                ) = item?;
                let kind = RecordKind::from_i64(kind_i)
                    .ok_or_else(|| anyhow::anyhow!("unknown record kind {kind_i}"))?;
                let hash = BlockKey::from_bytes(
                    <[u8; 16]>::try_from(hash_b.as_slice())
                        .map_err(|_| anyhow::anyhow!("bad hash length"))?,
                );
                let parent = parent_b
                    .map(|b| -> Result<BlockKey> {
                        Ok(BlockKey::from_bytes(<[u8; 16]>::try_from(b.as_slice()).map_err(
                            |_| anyhow::anyhow!("bad parent length"),
                        )?))
                    })
                    .transpose()?;
                let anchor = anchor_b
                    .map(|b| -> Result<BlockKey> {
                        Ok(BlockKey::from_bytes(<[u8; 16]>::try_from(b.as_slice()).map_err(
                            |_| anyhow::anyhow!("bad anchor length"),
                        )?))
                    })
                    .transpose()?;
                let phase = DiskPhase::from_code(state_i)
                    .ok_or_else(|| anyhow::anyhow!("unknown disk phase {state_i}"))?;
                rows.push(PersistedRow {
                    kind,
                    hash,
                    parent,
                    anchor,
                    block_idx: block_idx as u32,
                    block_len: block_len as u16,
                    token_end: token_end as usize,
                    lineage,
                    tier: tier_i.and_then(SnapTier::from_code),
                    bytes: bytes as u64,
                    phase,
                    generation: generation as u64,
                    seq: seq as u64,
                    crc32: crc as u32,
                    hits: hits as u64,
                    range_start: range_start as u32,
                    range_end: range_end as u32,
                    closure_mask: closure_mask as u32,
                });
            }
        }
        let mut snap_tail_deps = Vec::new();
        {
            let mut stmt = self
                .conn
                .prepare("SELECT snap, tail FROM snap_tail_deps ORDER BY snap, tail")?;
            let mapped = stmt.query_map([], |r| {
                let s: Vec<u8> = r.get(0)?;
                let t: Vec<u8> = r.get(1)?;
                Ok((s, t))
            })?;
            for item in mapped {
                let (s, t) = item?;
                let s = BlockKey::from_bytes(
                    <[u8; 16]>::try_from(s.as_slice()).map_err(|_| anyhow::anyhow!("bad dep"))?,
                );
                let t = BlockKey::from_bytes(
                    <[u8; 16]>::try_from(t.as_slice()).map_err(|_| anyhow::anyhow!("bad dep"))?,
                );
                snap_tail_deps.push((s, t));
            }
        }
        let mut snap_tail_manifests: BTreeMap<BlockKey, Vec<BlockKey>> = BTreeMap::new();
        {
            let mut stmt = self
                .conn
                .prepare("SELECT snap, deps FROM snap_tail_manifest ORDER BY snap")?;
            let mapped = stmt.query_map([], |r| {
                let s: Vec<u8> = r.get(0)?;
                let d: Vec<u8> = r.get(1)?;
                Ok((s, d))
            })?;
            for item in mapped {
                let (s, d) = item?;
                let snap = BlockKey::from_bytes(
                    <[u8; 16]>::try_from(s.as_slice())
                        .map_err(|_| anyhow::anyhow!("bad manifest snap"))?,
                );
                if d.len() % 16 != 0 {
                    bail!("corrupt snap_tail_manifest payload length {}", d.len());
                }
                let mut deps = Vec::with_capacity(d.len() / 16);
                for chunk in d.chunks_exact(16) {
                    let mut arr = [0u8; 16];
                    arr.copy_from_slice(chunk);
                    deps.push(BlockKey::from_bytes(arr));
                }
                deps.sort();
                deps.dedup();
                snap_tail_manifests.insert(snap, deps);
            }
        }
        let mut snap_closures: BTreeMap<BlockKey, Vec<super::closure::ClosureEntry>> = BTreeMap::new();
        {
            let mut stmt = self
                .conn
                .prepare("SELECT snap, entries FROM snap_closure_manifest ORDER BY snap")?;
            let mapped = stmt.query_map([], |r| {
                let s: Vec<u8> = r.get(0)?;
                let e: Vec<u8> = r.get(1)?;
                Ok((s, e))
            })?;
            for item in mapped {
                let (s, e) = item?;
                let snap = BlockKey::from_bytes(
                    <[u8; 16]>::try_from(s.as_slice())
                        .map_err(|_| anyhow::anyhow!("bad closure manifest snap"))?,
                );
                let entries = super::closure::decode_closure_entries(&e)
                    .ok_or_else(|| anyhow::anyhow!("corrupt snap_closure_manifest payload"))?;
                snap_closures.insert(snap, entries);
            }
        }
        let graves = self.load_graves()?;
        let (used_bytes, reserved_bytes) = self.totals()?;
        Ok(DbSnapshot {
            rows,
            snap_tail_deps,
            snap_tail_manifests,
            snap_closures,
            graves,
            used_bytes,
            reserved_bytes,
        })
    }

    pub fn load_graves(&self) -> Result<Vec<Grave>> {
        let mut stmt = self.conn.prepare(
            "SELECT kind, hash, reason, block_idx, token_end, lineage, seq
             FROM graves ORDER BY seq ASC",
        )?;
        let mapped = stmt.query_map([], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, Vec<u8>>(1)?,
                r.get::<_, i64>(2)?,
                r.get::<_, i64>(3)?,
                r.get::<_, i64>(4)?,
                r.get::<_, String>(5)?,
                r.get::<_, i64>(6)?,
            ))
        })?;
        let mut out = Vec::new();
        for item in mapped {
            let (kind, hash, reason, block_idx, token_end, lineage, seq) = item?;
            let Some(kind) = RecordKind::from_i64(kind) else { continue };
            let Some(reason) = DropReason::from_code(reason) else { continue };
            let Ok(arr) = <[u8; 16]>::try_from(hash.as_slice()) else { continue };
            out.push(Grave {
                key: RecordKey::new(kind, BlockKey::from_bytes(arr)),
                reason,
                block_idx: block_idx as u32,
                token_end: token_end as usize,
                lineage,
                seq: seq as u64,
            });
        }
        Ok(out)
    }

    pub fn totals(&self) -> Result<(u64, u64)> {
        let row: Option<(i64, i64)> = self
            .conn
            .query_row(
                "SELECT used_bytes, reserved_bytes FROM totals WHERE id = 1",
                [],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        let (u, r) = row.unwrap_or((0, 0));
        Ok((u.max(0) as u64, r.max(0) as u64))
    }

    pub fn update_snap_closure_mask(&mut self, hash: BlockKey, mask: u32) -> Result<()> {
        self.conn.execute(
            "UPDATE records SET closure_mask = ?2 WHERE kind = 1 AND hash = ?1",
            params![hash.to_bytes().as_slice(), mask as i64],
        )?;
        Ok(())
    }

    fn recompute_totals(tx: &rusqlite::Transaction<'_>) -> Result<()> {
        let used: i64 = tx.query_row(
            "SELECT COALESCE(SUM(bytes), 0) FROM records",
            [],
            |r| r.get(0),
        )?;
        let reserved: i64 = tx.query_row(
            "SELECT COALESCE(SUM(bytes), 0) FROM records WHERE state = 0",
            [],
            |r| r.get(0),
        )?;
        tx.execute(
            "INSERT INTO totals(id, used_bytes, reserved_bytes) VALUES (1, ?1, ?2)
             ON CONFLICT(id) DO UPDATE SET used_bytes = ?1, reserved_bytes = ?2",
            params![used, reserved],
        )?;
        Ok(())
    }

    /// Apply one transaction: upsert rows, delete rows, update recency seq,
    /// upsert bounded graves and recompute totals from the ledger rows.
    pub fn apply(
        &mut self,
        upserts: &[PersistedRow],
        snap_deps: &[(BlockKey, BlockKey)],
        deletes: &[RecordKey],
        touches: &[(RecordKey, u64)],
        graves: &[Grave],
        grave_cap: u64,
    ) -> Result<()> {
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let mut upserted_snaps: BTreeSet<BlockKey> = BTreeSet::new();
        let mut upserted_tails: BTreeSet<BlockKey> = BTreeSet::new();
        for row in upserts {
            tx.execute(
                "INSERT INTO records
                    (kind, hash, parent, anchor, block_idx, block_len, token_end, lineage, tier,
                     bytes, state, generation, seq, crc, hits, range_start, range_end, closure_mask)
                 VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18)
                 ON CONFLICT(kind, hash) DO UPDATE SET
                    parent=excluded.parent, anchor=excluded.anchor,
                    block_idx=excluded.block_idx, block_len=excluded.block_len,
                    token_end=excluded.token_end, lineage=excluded.lineage,
                    tier=excluded.tier, bytes=excluded.bytes, state=excluded.state,
                    generation=excluded.generation, seq=excluded.seq,
                    crc=excluded.crc, hits=excluded.hits,
                    range_start=excluded.range_start, range_end=excluded.range_end,
                    closure_mask=excluded.closure_mask",
                params![
                    row.kind as i64,
                    row.hash.to_bytes().as_slice(),
                    row.parent.map(|k| k.to_bytes().to_vec()),
                    row.anchor.map(|k| k.to_bytes().to_vec()),
                    row.block_idx as i64,
                    row.block_len as i64,
                    row.token_end as i64,
                    row.lineage,
                    row.tier.map(|t| t as i64),
                    row.bytes as i64,
                    row.phase.code(),
                    row.generation as i64,
                    row.seq as i64,
                    row.crc32 as i64,
                    row.hits as i64,
                    row.range_start as i64,
                    row.range_end as i64,
                    row.closure_mask as i64,
                ],
            )?;
            if row.kind == RecordKind::Snap {
                upserted_snaps.insert(row.hash);
                tx.execute(
                    "DELETE FROM snap_tail_deps WHERE snap = ?1",
                    params![row.hash.to_bytes().as_slice()],
                )?;
            } else if row.kind.is_tail() {
                upserted_tails.insert(row.hash);
            }
        }
        for (snap, tail) in snap_deps {
            tx.execute(
                "INSERT OR IGNORE INTO snap_tail_deps(snap, tail) VALUES (?1, ?2)",
                params![snap.to_bytes().as_slice(), tail.to_bytes().as_slice()],
            )?;
        }
        // Maintain the independent complete manifest per affected snapshot.
        let mut affected: BTreeSet<BlockKey> = upserted_snaps.clone();
        for (snap, _) in snap_deps {
            affected.insert(*snap);
        }
        for tail in &upserted_tails {
            let mut stmt = tx.prepare(
                "SELECT snap FROM snap_tail_deps WHERE tail = ?1",
            )?;
            let snaps: Vec<Vec<u8>> = stmt
                .query_map(params![tail.to_bytes().as_slice()], |r| r.get(0))?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            for b in snaps {
                if let Ok(arr) = <[u8; 16]>::try_from(b.as_slice()) {
                    affected.insert(BlockKey::from_bytes(arr));
                }
            }
        }
        for snap in affected {
            let mut complete: BTreeSet<BlockKey> = if upserted_snaps.contains(&snap) {
                BTreeSet::new()
            } else {
                let existing: Option<Vec<u8>> = tx
                    .query_row(
                        "SELECT deps FROM snap_tail_manifest WHERE snap = ?1",
                        params![snap.to_bytes().as_slice()],
                        |r| r.get(0),
                    )
                    .optional()?;
                let mut set = BTreeSet::new();
                if let Some(blob) = existing {
                    for chunk in blob.chunks_exact(16) {
                        let mut arr = [0u8; 16];
                        arr.copy_from_slice(chunk);
                        set.insert(BlockKey::from_bytes(arr));
                    }
                }
                set
            };
            for (s, t) in snap_deps {
                if *s == snap {
                    complete.insert(*t);
                }
            }
            let mut encoded = Vec::with_capacity(complete.len() * 16);
            for k in &complete {
                encoded.extend_from_slice(&k.to_bytes());
            }
            tx.execute(
                "INSERT INTO snap_tail_manifest(snap, deps) VALUES (?1, ?2)
                 ON CONFLICT(snap) DO UPDATE SET deps = excluded.deps",
                params![snap.to_bytes().as_slice(), encoded],
            )?;
            // Canonical closure metadata derived from the durable tail rows in
            // this same transaction (old closure entries are preserved only
            // for keys that remain in the complete set; new entries capture
            // the exact admitted metadata so later row tampering mismatches).
            let mut old_entries: Vec<super::closure::ClosureEntry> = Vec::new();
            if !upserted_snaps.contains(&snap) {
                if let Some(blob) = tx
                    .query_row(
                        "SELECT entries FROM snap_closure_manifest WHERE snap = ?1",
                        params![snap.to_bytes().as_slice()],
                        |r| r.get::<_, Vec<u8>>(0),
                    )
                    .optional()?
                {
                    if let Some(decoded) = super::closure::decode_closure_entries(&blob) {
                        old_entries = decoded;
                    }
                }
            }
            let mut new_entries: Vec<super::closure::ClosureEntry> = Vec::new();
            for dep in &complete {
                if let Some(e) = old_entries.iter().find(|e| e.key == *dep).copied() {
                    new_entries.push(e);
                    continue;
                }
                let row: Option<RecordRow> = tx
                    .query_row(
                        "SELECT kind, anchor, range_start, range_end, token_end, bytes FROM records
                         WHERE hash = ?1 AND kind IN (2, 3, 4)",
                        params![dep.to_bytes().as_slice()],
                        |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?)),
                    )
                    .optional()?;
                if let Some((kind_i, anchor_b, rs, re, te, bytes)) = row {
                    let Some(kind) = RecordKind::from_i64(kind_i) else { continue };
                    let Some(anchor_b) = anchor_b else { continue };
                    let Ok(anchor) = <[u8; 16]>::try_from(anchor_b.as_slice()) else { continue };
                    if bytes <= 0 {
                        continue;
                    }
                    new_entries.push(super::closure::ClosureEntry {
                        key: *dep,
                        kind,
                        anchor: BlockKey::from_bytes(anchor),
                        range_start: rs as u32,
                        range_end: re as u32,
                        token_end: te as usize,
                    });
                }
            }
            let encoded_entries = super::closure::encode_closure_entries(&new_entries);
            tx.execute(
                "INSERT INTO snap_closure_manifest(snap, entries) VALUES (?1, ?2)
                 ON CONFLICT(snap) DO UPDATE SET entries = excluded.entries",
                params![snap.to_bytes().as_slice(), encoded_entries],
            )?;
        }
        for key in deletes {
            tx.execute(
                "DELETE FROM records WHERE kind = ?1 AND hash = ?2",
                params![key.kind as i64, key.hash.to_bytes().as_slice()],
            )?;
            if key.kind == RecordKind::Snap {
                tx.execute(
                    "DELETE FROM snap_tail_deps WHERE snap = ?1",
                    params![key.hash.to_bytes().as_slice()],
                )?;
                tx.execute(
                    "DELETE FROM snap_tail_manifest WHERE snap = ?1",
                    params![key.hash.to_bytes().as_slice()],
                )?;
                tx.execute(
                    "DELETE FROM snap_closure_manifest WHERE snap = ?1",
                    params![key.hash.to_bytes().as_slice()],
                )?;
            }
        }
        for (key, seq) in touches {
            tx.execute(
                "UPDATE records SET seq = ?3 WHERE kind = ?1 AND hash = ?2",
                params![key.kind as i64, key.hash.to_bytes().as_slice(), *seq as i64],
            )?;
        }
        for g in graves {
            tx.execute(
                "INSERT INTO graves(kind, hash, reason, block_idx, token_end, lineage, seq)
                 VALUES (?1,?2,?3,?4,?5,?6,?7)
                 ON CONFLICT(kind, hash) DO UPDATE SET
                    reason=excluded.reason, block_idx=excluded.block_idx,
                    token_end=excluded.token_end, lineage=excluded.lineage,
                    seq=excluded.seq",
                params![
                    g.key.kind as i64,
                    g.key.hash.to_bytes().as_slice(),
                    g.reason.code(),
                    g.block_idx as i64,
                    g.token_end as i64,
                    g.lineage,
                    g.seq as i64,
                ],
            )?;
        }
        if grave_cap > 0 {
            let max_seq: Option<i64> = tx
                .query_row("SELECT MAX(seq) FROM graves", [], |r| r.get(0))
                .optional()?
                .flatten();
            if let Some(max_seq) = max_seq {
                let cutoff = max_seq.saturating_sub(grave_cap as i64);
                tx.execute("DELETE FROM graves WHERE seq <= ?1", params![cutoff])?;
            }
        }
        Self::recompute_totals(&tx)?;
        tx.commit()?;
        Ok(())
    }

}
