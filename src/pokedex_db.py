"""SQLite Pokédex storage, PokéAPI ingestion, and synthetic webcam data generation."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


TYPE_LABELS_ZH: dict[str, dict[str, str]] = {
    "normal": {"zh": "一般", "color": "#A8A77A"},
    "fire": {"zh": "火", "color": "#EE8130"},
    "water": {"zh": "水", "color": "#6390F0"},
    "electric": {"zh": "电", "color": "#F7D02C"},
    "grass": {"zh": "草", "color": "#7AC74C"},
    "ice": {"zh": "冰", "color": "#96D9D6"},
    "fighting": {"zh": "格斗", "color": "#C22E28"},
    "poison": {"zh": "毒", "color": "#A33EA1"},
    "ground": {"zh": "地面", "color": "#E2BF65"},
    "flying": {"zh": "飞行", "color": "#A98FF3"},
    "psychic": {"zh": "超能力", "color": "#F95587"},
    "bug": {"zh": "虫", "color": "#A6B91A"},
    "rock": {"zh": "岩石", "color": "#B6A136"},
    "ghost": {"zh": "幽灵", "color": "#735797"},
    "dragon": {"zh": "龙", "color": "#6F35FC"},
    "dark": {"zh": "恶", "color": "#705746"},
    "steel": {"zh": "钢", "color": "#B7B7CE"},
    "fairy": {"zh": "妖精", "color": "#D685AD"},
}


# National-Dex generation boundaries: (gen, start_id, end_id, name_zh, name_en).
GENERATION_RANGES: tuple[tuple[int, int, int, str, str], ...] = (
    (1, 1, 151, "关都", "Kanto"),
    (2, 152, 251, "城都", "Johto"),
    (3, 252, 386, "丰缘", "Hoenn"),
    (4, 387, 493, "神奥", "Sinnoh"),
    (5, 494, 649, "合众", "Unova"),
    (6, 650, 721, "卡洛斯", "Kalos"),
    (7, 722, 809, "阿罗拉", "Alola"),
    (8, 810, 905, "伽勒尔", "Galar"),
    (9, 906, 1025, "帕底亚", "Paldea"),
)


def pokemon_generation(pokemon_id: int) -> int:
    """Return the National-Dex generation (1-9) for a Pokémon id.

    Out-of-range ids are clamped so historical callers never crash: ids below
    the first entry map to generation 1 and ids beyond the National Dex map to
    the newest (generation 9). No database schema change is required; the value
    is derived purely from the primary-key id at read time.
    """
    identifier = int(pokemon_id)
    if identifier < 1:
        return 1
    if identifier > 1025:
        return 9
    for generation, start_id, end_id, _name_zh, _name_en in GENERATION_RANGES:
        if start_id <= identifier <= end_id:
            return generation
    return 9


_SCHEMA = """
CREATE TABLE IF NOT EXISTS pokemon (
    id INTEGER PRIMARY KEY,
    slug TEXT UNIQUE NOT NULL,
    name_zh TEXT NOT NULL,
    name_en TEXT NOT NULL,
    types_json TEXT NOT NULL,
    height_m REAL,
    weight_kg REAL,
    hp INTEGER,
    attack INTEGER,
    defense INTEGER,
    sp_atk INTEGER,
    sp_def INTEGER,
    speed INTEGER,
    flavor_text_zh TEXT,
    artwork_path TEXT
);

CREATE TABLE IF NOT EXISTS sightings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    pokemon_id INTEGER NOT NULL,
    confidence REAL NOT NULL,
    captured_at TEXT NOT NULL,
    source TEXT NOT NULL,
    model_name TEXT,
    FOREIGN KEY(pokemon_id) REFERENCES pokemon(id)
);

CREATE TABLE IF NOT EXISTS pokemon_prototypes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    pokemon_id INTEGER NOT NULL,
    model_tag TEXT NOT NULL,
    embedding_json TEXT NOT NULL,
    source TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY(pokemon_id) REFERENCES pokemon(id)
);
"""


_POKEMON_SELECT = """
SELECT
    p.*,
    CASE WHEN COUNT(s.id) > 0 THEN 1 ELSE 0 END AS discovered,
    COUNT(s.id) AS capture_count,
    MAX(s.confidence) AS best_confidence
FROM pokemon AS p
LEFT JOIN sightings AS s ON s.pokemon_id = p.id
"""


class PokedexDB:
    """Small SQLite repository for Pokémon metadata and discovery sightings."""

    def __init__(self, db_path: str | Path = "data/pokedex.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        """Open one connection with row access and foreign keys enabled."""
        connection = sqlite3.connect(self.db_path, timeout=30.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def _initialize(self) -> None:
        """Create the Pokédex tables when opening a new database."""
        self._init_db()

    def _init_db(self) -> None:
        """Initialize metadata, sightings, and prototype tables in SQLite."""
        with self._connect() as connection:
            connection.executescript(_SCHEMA)

    @staticmethod
    def _decode_types(types_json: str) -> list[str]:
        """Parse stored types and normalize legacy API-shaped type entries."""
        try:
            values = json.loads(types_json)
        except (TypeError, json.JSONDecodeError):
            return []
        if not isinstance(values, list):
            return []
        types: list[str] = []
        for value in values:
            if isinstance(value, str):
                types.append(value)
            elif isinstance(value, dict):
                type_value = value.get("type", value)
                if isinstance(type_value, dict) and isinstance(type_value.get("name"), str):
                    types.append(type_value["name"])
        return types

    @classmethod
    def _row_to_pokemon(cls, row: sqlite3.Row) -> dict[str, Any]:
        """Convert a joined database row to a JSON-safe Pokémon record."""
        record = dict(row)
        types = cls._decode_types(str(record.pop("types_json", "[]")))
        record["types"] = types
        record["types_zh"] = [
            TYPE_LABELS_ZH.get(type_name, {}).get("zh", type_name)
            for type_name in types
        ]
        record["discovered"] = bool(record.get("discovered", 0))
        record["capture_count"] = int(record.get("capture_count", 0))
        confidence = record.get("best_confidence")
        record["best_confidence"] = None if confidence is None else float(confidence)
        record["generation"] = pokemon_generation(int(record["id"]))
        return record

    def upsert_pokemon(self, entry: dict[str, Any]) -> None:
        """Insert or update one National-Dex Pokémon record."""
        types_value = entry.get("types_json")
        if types_value is None:
            types = entry.get("types", [])
            if isinstance(types, str):
                types = [types]
            types_value = json.dumps(types, ensure_ascii=False)
        name_en = str(entry["name_en"])
        values = (
            int(entry["id"]),
            str(entry["slug"]),
            str(entry.get("name_zh") or name_en),
            name_en,
            str(types_value),
            entry.get("height_m"),
            entry.get("weight_kg"),
            entry.get("hp"),
            entry.get("attack"),
            entry.get("defense"),
            entry.get("sp_atk"),
            entry.get("sp_def"),
            entry.get("speed"),
            entry.get("flavor_text_zh"),
            entry.get("artwork_path"),
        )
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO pokemon (
                    id, slug, name_zh, name_en, types_json, height_m, weight_kg,
                    hp, attack, defense, sp_atk, sp_def, speed,
                    flavor_text_zh, artwork_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(slug) DO UPDATE SET
                    id = excluded.id,
                    name_zh = excluded.name_zh,
                    name_en = excluded.name_en,
                    types_json = excluded.types_json,
                    height_m = excluded.height_m,
                    weight_kg = excluded.weight_kg,
                    hp = excluded.hp,
                    attack = excluded.attack,
                    defense = excluded.defense,
                    sp_atk = excluded.sp_atk,
                    sp_def = excluded.sp_def,
                    speed = excluded.speed,
                    flavor_text_zh = excluded.flavor_text_zh,
                    artwork_path = excluded.artwork_path
                """,
                values,
            )

    def get_by_id(self, pokemon_id: int) -> dict[str, Any] | None:
        """Return one Pokémon by National-Dex ID."""
        query = _POKEMON_SELECT + " WHERE p.id = ? GROUP BY p.id LIMIT 1"
        with self._connect() as connection:
            row = connection.execute(query, (int(pokemon_id),)).fetchone()
        return None if row is None else self._row_to_pokemon(row)

    def get_by_slug(self, slug: str) -> dict[str, Any] | None:
        """Return one Pokémon by full slug, API name, or plain English name."""
        normalized = slug.strip()
        if not normalized:
            return None
        exact_query = _POKEMON_SELECT + " WHERE p.slug = ? COLLATE NOCASE GROUP BY p.id LIMIT 1"
        fallback_query = _POKEMON_SELECT + """
            WHERE p.name_en = ? COLLATE NOCASE
               OR (
                    INSTR(p.slug, '_') > 0
                    AND SUBSTR(p.slug, INSTR(p.slug, '_') + 1) = ? COLLATE NOCASE
               )
            GROUP BY p.id
            ORDER BY p.id
            LIMIT 1
        """
        with self._connect() as connection:
            row = connection.execute(exact_query, (normalized,)).fetchone()
            if row is None:
                row = connection.execute(
                    fallback_query, (normalized, normalized)
                ).fetchone()
        return None if row is None else self._row_to_pokemon(row)

    def list_all(self, discovered_only: bool = False) -> list[dict[str, Any]]:
        """List Pokémon in National-Dex order with sighting aggregates."""
        query = _POKEMON_SELECT + " GROUP BY p.id"
        if discovered_only:
            query += " HAVING COUNT(s.id) > 0"
        query += " ORDER BY p.id"
        with self._connect() as connection:
            rows = connection.execute(query).fetchall()
        return [self._row_to_pokemon(row) for row in rows]

    def record_sighting(
        self,
        pokemon_id: int,
        confidence: float,
        source: str = "webcam",
        model_name: str = "",
    ) -> dict[str, Any]:
        """Record one detection and return the inserted sighting."""
        confidence_value = float(confidence)
        if not 0.0 <= confidence_value <= 1.0:
            raise ValueError("confidence must be in the range [0, 1].")
        captured_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO sightings (
                    pokemon_id, confidence, captured_at, source, model_name
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (int(pokemon_id), confidence_value, captured_at, source, model_name),
            )
            sighting_id = int(cursor.lastrowid)
        return {
            "id": sighting_id,
            "pokemon_id": int(pokemon_id),
            "confidence": confidence_value,
            "captured_at": captured_at,
            "source": source,
            "model_name": model_name,
        }

    def list_sightings(self, limit: int = 50) -> list[dict[str, Any]]:
        """List recent sightings joined with Pokémon identity and artwork fields."""
        if limit < 0:
            raise ValueError("limit cannot be negative.")
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT
                    s.id, s.pokemon_id, s.confidence, s.captured_at,
                    s.source, s.model_name,
                    p.name_zh, p.name_en, p.slug, p.artwork_path
                FROM sightings AS s
                JOIN pokemon AS p ON p.id = s.pokemon_id
                ORDER BY s.captured_at DESC, s.id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_progress(self) -> dict[str, int]:
        """Return discovered and total Pokémon counts."""
        with self._connect() as connection:
            total = int(connection.execute("SELECT COUNT(*) FROM pokemon").fetchone()[0])
            discovered = int(
                connection.execute(
                    "SELECT COUNT(DISTINCT pokemon_id) FROM sightings"
                ).fetchone()[0]
            )
        return {"discovered": discovered, "total": total}

    def add_prototype(
        self,
        pokemon_id: int,
        embedding: list[float],
        model_tag: str,
        source: str = "webcam",
    ) -> dict[str, Any]:
        """Persist one normalized real-world embedding for a Pokémon."""
        vector = [float(value) for value in embedding]
        if not vector or not all(np.isfinite(value) for value in vector):
            raise ValueError("embedding must contain finite numeric values.")
        if not model_tag:
            raise ValueError("model_tag cannot be empty.")
        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        embedding_json = json.dumps(vector, separators=(",", ":"))
        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO pokemon_prototypes (
                    pokemon_id, model_tag, embedding_json, source, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (int(pokemon_id), model_tag, embedding_json, source, created_at),
            )
            prototype_id = int(cursor.lastrowid)
        return {
            "id": prototype_id,
            "pokemon_id": int(pokemon_id),
            "model_tag": model_tag,
            "embedding": vector,
            "source": source,
            "created_at": created_at,
        }

    def list_prototypes(
        self, model_tag: str | None = None
    ) -> list[dict[str, Any]]:
        """List enrolled prototypes with Pokémon identity and parsed embeddings."""
        query = """
            SELECT
                pp.id, pp.pokemon_id, pp.model_tag, pp.embedding_json,
                pp.source, pp.created_at, p.slug, p.name_zh
            FROM pokemon_prototypes AS pp
            JOIN pokemon AS p ON p.id = pp.pokemon_id
        """
        parameters: tuple[Any, ...] = ()
        if model_tag is not None:
            query += " WHERE pp.model_tag = ?"
            parameters = (model_tag,)
        query += " ORDER BY pp.id"
        with self._connect() as connection:
            rows = connection.execute(query, parameters).fetchall()
        prototypes: list[dict[str, Any]] = []
        for row in rows:
            record = dict(row)
            record["embedding"] = [
                float(value) for value in json.loads(record.pop("embedding_json"))
            ]
            prototypes.append(record)
        return prototypes

    def count_prototypes_by_pokemon(
        self, model_tag: str | None = None
    ) -> dict[int, int]:
        """Count enrolled prototypes per Pokémon, optionally for one model tag."""
        query = "SELECT pokemon_id, COUNT(*) AS count FROM pokemon_prototypes"
        parameters: tuple[Any, ...] = ()
        if model_tag is not None:
            query += " WHERE model_tag = ?"
            parameters = (model_tag,)
        query += " GROUP BY pokemon_id"
        with self._connect() as connection:
            rows = connection.execute(query, parameters).fetchall()
        return {int(row["pokemon_id"]): int(row["count"]) for row in rows}

    def delete_prototype(self, prototype_id: int) -> bool:
        """Delete one enrolled prototype by id, returning whether a row was removed."""
        with self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM pokemon_prototypes WHERE id = ?",
                (int(prototype_id),),
            )
            return cursor.rowcount > 0

    def clear_prototypes(
        self,
        *,
        pokemon_id: int | None = None,
        model_tag: str | None = None,
    ) -> int:
        """Delete enrolled prototypes matching the given filters, returning the count."""
        query = "DELETE FROM pokemon_prototypes"
        conditions: list[str] = []
        parameters: list[Any] = []
        if pokemon_id is not None:
            conditions.append("pokemon_id = ?")
            parameters.append(int(pokemon_id))
        if model_tag is not None:
            conditions.append("model_tag = ?")
            parameters.append(model_tag)
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        with self._connect() as connection:
            cursor = connection.execute(query, tuple(parameters))
            return int(cursor.rowcount)


def _request_with_retry(
    url: str, *, timeout: float, retries: int = 3
) -> bytes:
    """GET a URL with a descriptive user agent and exponential retry."""
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "PokemonThesisResearch/1.0 (educational project)"},
    )
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except (urllib.error.URLError, TimeoutError, OSError):
            if attempt + 1 >= retries:
                raise
            time.sleep(0.5 * (2**attempt))
    raise RuntimeError(f"Failed to download {url}")


def _fetch_json(url: str, *, timeout: float) -> dict[str, Any]:
    """Download and decode one PokéAPI JSON document."""
    payload = json.loads(_request_with_retry(url, timeout=timeout).decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object from {url}")
    return payload


def _download_png(url: str, destination: Path, *, timeout: float) -> Path | None:
    """Download one optional sprite atomically, returning None on a missing URL."""
    if not url:
        return None
    try:
        payload = _request_with_retry(url, timeout=timeout)
    except (urllib.error.URLError, TimeoutError, OSError):
        return None
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    temporary.write_bytes(payload)
    temporary.replace(destination)
    return destination


def _localized_value(
    entries: list[dict[str, Any]], languages: tuple[str, ...], field: str
) -> str | None:
    """Select the first non-empty localized text in language priority order."""
    by_language: dict[str, str] = {}
    for entry in entries:
        language = entry.get("language")
        value = entry.get(field)
        if isinstance(language, dict) and isinstance(value, str):
            code = str(language.get("name", "")).lower()
            if value.strip():
                by_language.setdefault(code, value)
    for language in languages:
        normalized = language.lower()
        if normalized in by_language:
            return by_language[normalized]
    return None


def _fetch_one_pokemon(
    pokemon_id: int,
    assets_dir: Path,
    *,
    timeout: float,
    reuse_existing_artwork: bool = False,
    download_shiny: bool = False,
) -> dict[str, Any]:
    """Fetch metadata and optional artwork for one National-Dex entry."""
    pokemon = _fetch_json(
        f"https://pokeapi.co/api/v2/pokemon/{pokemon_id}", timeout=timeout
    )
    species = _fetch_json(
        f"https://pokeapi.co/api/v2/pokemon-species/{pokemon_id}", timeout=timeout
    )
    api_name = str(pokemon["name"])
    directed = assets_dir / f"{pokemon_id:03d}_{api_name}"
    sprites = pokemon.get("sprites") or {}
    other = sprites.get("other") or {}
    official = other.get("official-artwork") or {}
    home = other.get("home") or {}

    official_destination = directed / "official_artwork.png"
    home_destination = directed / "home.png"
    shiny_destination = directed / "official_shiny.png"
    if reuse_existing_artwork:
        official_path = (
            official_destination if official_destination.is_file() else None
        )
        home_path = home_destination if home_destination.is_file() else None
        shiny_path = shiny_destination if shiny_destination.is_file() else None
    else:
        official_path = _download_png(
            official.get("front_default"),
            official_destination,
            timeout=timeout,
        )
        home_path = _download_png(
            home.get("front_default"),
            home_destination,
            timeout=timeout,
        )
        if download_shiny:
            shiny_path = _download_png(
                official.get("front_shiny"),
                shiny_destination,
                timeout=timeout,
            )
        else:
            shiny_path = (
                shiny_destination if shiny_destination.is_file() else None
            )
    artwork_path = official_path or home_path or shiny_path

    names = species.get("names") or []
    flavor_entries = species.get("flavor_text_entries") or []
    name_en = _localized_value(names, ("en",), "name") or api_name.replace("-", " ").title()
    name_zh = (
        _localized_value(names, ("zh-Hans", "zh-Hant", "en"), "name")
        or name_en
    )
    flavor = _localized_value(
        flavor_entries,
        ("zh-Hans", "zh-Hant", "en"),
        "flavor_text",
    )
    if flavor is not None:
        flavor = re.sub(r"[\n\f\r\t ]+", " ", flavor).strip()

    stats = {
        str(item.get("stat", {}).get("name")): int(item.get("base_stat", 0))
        for item in pokemon.get("stats", [])
        if isinstance(item, dict)
    }
    types = [
        str(item.get("type", {}).get("name"))
        for item in sorted(
            pokemon.get("types", []), key=lambda value: int(value.get("slot", 0))
        )
        if isinstance(item, dict) and item.get("type")
    ]
    return {
        "id": pokemon_id,
        "slug": f"{pokemon_id:03d}_{api_name}",
        "name_zh": name_zh,
        "name_en": name_en,
        "types": types,
        "height_m": float(pokemon.get("height", 0)) / 10.0,
        "weight_kg": float(pokemon.get("weight", 0)) / 10.0,
        "hp": stats.get("hp"),
        "attack": stats.get("attack"),
        "defense": stats.get("defense"),
        "sp_atk": stats.get("special-attack"),
        "sp_def": stats.get("special-defense"),
        "speed": stats.get("speed"),
        "flavor_text_zh": flavor,
        "artwork_path": None if artwork_path is None else str(artwork_path),
    }


def fetch_gen1_pokedex(
    db_path: str | Path,
    assets_dir: str | Path,
    *,
    start_id: int = 1,
    end_id: int = 151,
    max_workers: int = 8,
    timeout: float = 20,
    refresh_metadata: bool = False,
    download_shiny: bool = False,
) -> dict[str, Any]:
    """Fetch Gen-1 metadata and artwork concurrently, resuming completed entries."""
    if start_id < 1 or end_id < start_id:
        raise ValueError("start_id must be positive and no greater than end_id.")
    if max_workers < 1 or timeout <= 0:
        raise ValueError("max_workers and timeout must be positive.")
    database = PokedexDB(db_path)
    asset_root = Path(assets_dir)
    asset_root.mkdir(parents=True, exist_ok=True)
    pending: list[tuple[int, bool]] = []
    skipped = 0
    for pokemon_id in range(start_id, end_id + 1):
        existing = database.get_by_id(pokemon_id)
        artwork = existing.get("artwork_path") if existing else None
        artwork_exists = bool(artwork and Path(str(artwork)).is_file())
        if artwork_exists and not refresh_metadata:
            skipped += 1
        else:
            pending.append((pokemon_id, artwork_exists))

    fetched = 0
    failures: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                _fetch_one_pokemon,
                pokemon_id,
                asset_root,
                timeout=timeout,
                reuse_existing_artwork=reuse_artwork,
                download_shiny=download_shiny,
            ): pokemon_id
            for pokemon_id, reuse_artwork in pending
        }
        completed = 0
        for future in as_completed(futures):
            pokemon_id = futures[future]
            try:
                database.upsert_pokemon(future.result())
                fetched += 1
            except Exception as exc:
                failures.append({"id": pokemon_id, "error": str(exc)})
            completed += 1
            if len(pending) >= 50 and completed % 50 == 0:
                print(
                    f"[sync] {fetched}/{len(pending)} fetched "
                    f"(skipped={skipped}, failed={len(failures)})",
                    flush=True,
                )
    failures.sort(key=lambda item: int(item["id"]))
    return {"fetched": fetched, "skipped": skipped, "failed": failures}


# Backward-compatible alias: the fetcher now spans the full National Dex.
fetch_pokedex = fetch_gen1_pokedex


def _make_background(rng: np.random.Generator, image_size: int) -> Image.Image:
    """Create a varied synthetic desk, phone-screen, card, or paper backdrop."""
    mode = int(rng.integers(0, 6))
    coordinates = np.linspace(0.0, 1.0, image_size, dtype=np.float32)
    grid_y, grid_x = np.meshgrid(coordinates, coordinates, indexing="ij")
    color_a = rng.uniform(35.0, 225.0, size=3).astype(np.float32)
    color_b = rng.uniform(35.0, 225.0, size=3).astype(np.float32)
    if mode == 0:
        pixels = np.broadcast_to(color_a, (image_size, image_size, 3)).copy()
    elif mode == 1:
        gradient = grid_x if rng.random() < 0.5 else grid_y
        pixels = (
            color_a[None, None, :] * (1.0 - gradient[..., None])
            + color_b[None, None, :] * gradient[..., None]
        )
    elif mode == 2:
        pixels = np.broadcast_to(color_a, (image_size, image_size, 3)).copy()
        pixels += rng.normal(0.0, 8.0, size=pixels.shape).astype(np.float32)
    elif mode == 3:
        paper = np.full((image_size, image_size, 3), 224.0, dtype=np.float32)
        paper += rng.normal(0.0, 5.0, size=paper.shape).astype(np.float32)
        line_positions = rng.choice(image_size, size=max(2, image_size // 18), replace=False)
        paper[line_positions, :, :] -= 8.0
        pixels = paper
    else:
        period = float(rng.uniform(8.0, 25.0))
        phase = grid_x * period + grid_y * float(rng.uniform(-1.0, 1.0))
        stripe_mask = (np.sin(phase * np.pi) > 0.0)[..., None]
        pixels = np.where(
            stripe_mask,
            color_a[None, None, :],
            color_b[None, None, :],
        ).astype(np.float32)
    if mode % 2 == 0:
        distance = np.sqrt(
            (grid_x - float(rng.uniform(0.25, 0.75))) ** 2
            + (grid_y - float(rng.uniform(0.25, 0.75))) ** 2
        )
        vignette = np.clip(1.12 - 0.42 * distance, 0.58, 1.0)
        pixels *= vignette[..., None]
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))


def _synthesize_webcam_image(
    sprites: list[Image.Image],
    rng: np.random.Generator,
    image_size: int,
) -> Image.Image:
    """Composite one rotated sprite with camera-like transforms and noise."""
    background = _make_background(rng, image_size)
    sprite = sprites[int(rng.integers(0, len(sprites)))]
    scale = float(rng.uniform(0.55, 0.92))
    target = max(1, int(round(image_size * scale)))
    width, height = sprite.size
    resize_ratio = target / max(width, height)
    resized = sprite.resize(
        (max(1, int(width * resize_ratio)), max(1, int(height * resize_ratio))),
        Image.Resampling.LANCZOS,
    )
    angle = float(rng.uniform(-25.0, 25.0))
    rotated = resized.rotate(
        angle, resample=Image.Resampling.BICUBIC, expand=True
    )
    jitter = float(rng.uniform(-0.09, 0.09))
    left = int((image_size - rotated.width) / 2 + jitter * image_size)
    top = int((image_size - rotated.height) / 2 + jitter * image_size)
    background.paste(rotated, (left, top), rotated)
    background = ImageEnhance.Brightness(background).enhance(
        float(rng.uniform(0.82, 1.18))
    )
    background = ImageEnhance.Contrast(background).enhance(
        float(rng.uniform(0.85, 1.15))
    )
    if rng.random() < 0.55:
        background = background.filter(
            ImageFilter.GaussianBlur(radius=float(rng.uniform(0.35, 0.9)))
        )
    pixels = np.asarray(background, dtype=np.float32)
    if rng.random() < 0.7:
        pixels += rng.normal(
            float(rng.uniform(1.0, 4.5)),
            float(rng.uniform(1.0, 3.0)),
            size=pixels.shape,
        ).astype(np.float32)
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))


def generate_pokedex_imagefolder(
    db_path: str | Path,
    output_dir: str | Path,
    *,
    image_size: int = 128,
    train_per_class: int = 24,
    val_per_class: int = 4,
    test_per_class: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate camera-robust synthetic ImageFolder splits from downloaded artwork."""
    if image_size < 1:
        raise ValueError("image_size must be positive.")
    counts = {
        "train": int(train_per_class),
        "val": int(val_per_class),
        "test": int(test_per_class),
    }
    if any(value < 0 for value in counts.values()):
        raise ValueError("Per-class image counts cannot be negative.")
    database = PokedexDB(db_path)
    output_root = Path(output_dir)
    split_roots = np.random.SeedSequence(seed).spawn(3)
    generators = {
        "train": np.random.default_rng(split_roots[0]),
        "val": np.random.default_rng(split_roots[1]),
        "test": np.random.default_rng(split_roots[2]),
    }
    generated = {split: 0 for split in counts}
    generated_classes = 0
    for split in counts:
        split_root = output_root / split
        if split_root.is_dir():
            for stale_image in split_root.glob("*/*.png"):
                stale_image.unlink()

    for pokemon in database.list_all():
        artwork_path = pokemon.get("artwork_path")
        if not artwork_path:
            continue
        artwork_folder = Path(str(artwork_path)).parent
        if not artwork_folder.is_dir():
            continue
        sprites: list[Image.Image] = []
        for image_path in sorted(artwork_folder.glob("*.png")):
            try:
                with Image.open(image_path) as source:
                    sprites.append(source.convert("RGBA"))
            except OSError:
                continue
        if not sprites:
            continue
        generated_classes += 1
        slug = str(pokemon["slug"])
        for split, count in counts.items():
            directory = output_root / split / slug
            directory.mkdir(parents=True, exist_ok=True)
            for image_index in range(count):
                image = _synthesize_webcam_image(
                    sprites, generators[split], image_size
                )
                image.save(directory / f"{image_index:04d}.png")
                generated[split] += 1

    return {
        "num_classes": generated_classes,
        "train_images": generated["train"],
        "val_images": generated["val"],
        "test_images": generated["test"],
        "output_dir": str(output_root),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build and synthesize the Gen-1 Pokédex.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    fetch_parser = subparsers.add_parser("fetch", help="Fetch Pokémon from PokéAPI.")
    fetch_parser.add_argument("--db", default="data/pokedex.db")
    fetch_parser.add_argument("--assets-dir", default="data/pokedex_assets")
    fetch_parser.add_argument("--start-id", type=int, default=1)
    fetch_parser.add_argument("--end-id", type=int, default=151)
    fetch_parser.add_argument(
        "--max-workers",
        "--workers",
        dest="max_workers",
        type=int,
        default=8,
        help="Number of concurrent download workers.",
    )
    fetch_parser.add_argument("--timeout", type=float, default=20)
    fetch_parser.add_argument(
        "--force-metadata",
        action="store_true",
        help="Refresh names/flavor text while reusing existing artwork files.",
    )
    fetch_parser.add_argument(
        "--download-shiny",
        action="store_true",
        help="Also download official shiny artwork (slower, more disk).",
    )

    generate_parser = subparsers.add_parser(
        "generate", help="Generate a synthetic ImageFolder dataset."
    )
    generate_parser.add_argument("--db", default="data/pokedex.db")
    generate_parser.add_argument("--output-dir", default="data/pokemon_gen1")
    generate_parser.add_argument("--image-size", type=int, default=128)
    generate_parser.add_argument("--train-per-class", type=int, default=24)
    generate_parser.add_argument("--val-per-class", type=int, default=4)
    generate_parser.add_argument("--test-per-class", type=int, default=4)
    generate_parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    """Run the Pokédex fetch or synthetic dataset command."""
    args = _build_parser().parse_args()
    if args.command == "fetch":
        result = fetch_gen1_pokedex(
            args.db,
            args.assets_dir,
            start_id=args.start_id,
            end_id=args.end_id,
            max_workers=args.max_workers,
            timeout=args.timeout,
            refresh_metadata=args.force_metadata,
            download_shiny=args.download_shiny,
        )
    else:
        result = generate_pokedex_imagefolder(
            args.db,
            args.output_dir,
            image_size=args.image_size,
            train_per_class=args.train_per_class,
            val_per_class=args.val_per_class,
            test_per_class=args.test_per_class,
            seed=args.seed,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
