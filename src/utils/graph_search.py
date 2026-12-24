import logging
import pickle
import re
import src.config.settings as settings
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Tuple, Any, Set

from src.utils.snapshot_source import local_details, snapshot

logger = logging.getLogger(__name__)


@dataclass
class Action:
    action: str
    source_id: Tuple[int]
    chapter_id: Optional[int] = None
    quotes: Optional[List[str]] = field(default_factory=list)


@dataclass
class BookNode:
    main_name: str  # Имя персонажа или объекта
    classification: str  # Классификация NER. Возможные классы: ['персонаж', 'место', 'организация', 'термин', 'сила природы']
    alt_names: Optional[List[str]] = field(
        default_factory=list
    )  # Альтернативные имена персонажей или мест. К примеру, один и тот же человек может быть по разному назван разными персонажами. Главным именем считается его основное имя, с которым он большую частью сюжета фигурирует. Все остальные имена и прозвища - альтернативные имена.
    actions: Optional[List[Action]] = field(
        default_factory=list
    )  # Краткий пересказ всех действий, которые делал персонаж в книге.
    cluster_id: Optional[str] = None
    profile_summary: str = ""
    profile_version: int = 0
    profile_source_ids: List[int] = field(default_factory=list)
    mention_source_ids: List[int] = field(default_factory=list)


@dataclass
class AllBookNodes:
    nodes: Dict[str, BookNode] = field(default_factory=dict)
    names_list: Dict[str, str] = field(default_factory=dict)


@dataclass
class Description:
    description: str
    type: str
    source_id: Tuple[int]
    chapter_id: Optional[int] = None
    quotes: Optional[List[str]] = field(default_factory=list)


@dataclass
class BookEdges:
    object_1: str  # Объект 1 (имя)
    object_2: str  # Объект 2 (имя)
    description: List[Description]  # Характер связи - незафиксированный класс, абзац


@dataclass
class AllBooksEdges:
    relationships: Dict[Tuple[str], BookEdges]


@dataclass
class BookGraph:
    nodes: AllBookNodes
    relationships: AllBooksEdges
    processed_source_ids: List[int] = field(default_factory=list)


# Кастомный Unpickler
class CustomUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        # Игнорируем модуль и ищем класс по имени в глобальных переменных
        try:
            return globals()[name]
        except KeyError:
            raise AttributeError(f"Class '{name}' not found in globals")


# Загрузка графа с использованием CustomUnpickler
try:
    with open(settings.GRAPH_PICKLE_PATH, "rb") as file:
        unpickler = CustomUnpickler(file)
        book_graph = unpickler.load()
except Exception as e:
    logger.warning(
        "Failed to load graph pickle from %s, using empty graph. Error: %s",
        settings.GRAPH_PICKLE_PATH,
        e,
    )
    book_graph = BookGraph(
        nodes=AllBookNodes(nodes={}, names_list={}),
        relationships=AllBooksEdges(relationships={}),
    )


def _tokenize(text: str) -> Set[str]:
    if not text:
        return set()
    return {t for t in re.findall(r"[a-zA-Zа-яА-ЯёЁ0-9]+", text.lower()) if len(t) >= 3}


def _load_snapshot_indexes(snapshot_dir: str) -> Dict[str, List[Dict[str, Any]]]:
    return snapshot(snapshot_dir)[1]


def search_entity_chapter_index(
    query: str,
    hinted_entity_ids: Optional[List[str]] = None,
    snapshot_dir: Optional[str] = None,
    top_k: int = 10,
) -> Dict[str, Any]:
    """
    Поиск кандидатов по entity_chapter_index для guided deterministic retrieval.
    """
    snapshot = _load_snapshot_indexes(snapshot_dir if snapshot_dir else "")
    rows = snapshot["entity_chapter_index"]
    hinted = {x for x in (hinted_entity_ids or []) if isinstance(x, str)}
    q_tokens = _tokenize(query)

    scored: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    for row in rows:
        text = " ".join(
            [str(row.get("main_name", ""))]
            + [str(x) for x in (row.get("aliases") or [])]
        )
        overlap = q_tokens.intersection(_tokenize(text))
        score = float(len(overlap))
        if row.get("entity_id") and row["entity_id"] in hinted:
            score += 2.0
        if score <= 0:
            rejected.append({"entity_id": row.get("entity_id"), "reason": "no_overlap"})
            continue
        scored.append(
            {
                "entity_id": row.get("entity_id"),
                "main_name": row.get("main_name"),
                "chapters": row.get("chapters") or [],
                "aliases": row.get("aliases") or [],
                "profile_summary": row.get("profile_summary") or "",
                **local_details(row),
                "mentions_count": row.get("mentions_count", 0),
                "score": score,
            }
        )
    scored.sort(key=lambda x: (x["score"], x.get("mentions_count", 0)), reverse=True)
    selected = scored[:top_k]

    chapter_ids: Set[int] = set()
    for item in selected:
        for cid in item.get("chapters", []):
            if isinstance(cid, int):
                chapter_ids.add(cid)

    return {
        "entities": selected,
        "chapter_ids": sorted(chapter_ids),
        "selected_items": selected,
        "rejected_items": rejected[:30],
        "reason": "entity_chapter_index lookup",
    }


def traverse_relations_for_entities(
    entity_names: List[str],
    snapshot_dir: Optional[str] = None,
    max_edges: int = 25,
) -> Dict[str, Any]:
    """
    Ограниченный traversal по relations_merged:
    оставляем ребра, где хотя бы одна сторона в релевантных сущностях.
    """
    snapshot = _load_snapshot_indexes(snapshot_dir if snapshot_dir else "")
    relations = snapshot["relations_merged"]
    names = {n.lower() for n in entity_names if isinstance(n, str) and n.strip()}

    selected: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    for rel in relations:
        src = str(rel.get("source_entity", "")).lower()
        dst = str(rel.get("target_entity", "")).lower()
        if src in names or dst in names:
            selected.append(
                {
                    "relation_id": rel.get("relation_id"),
                    "source_entity": rel.get("source_entity"),
                    "source_entity_id": rel.get("source_entity_id"),
                    "target_entity_id": rel.get("target_entity_id"),
                    "source_id": rel.get("source_id"),
                    "target_entity": rel.get("target_entity"),
                    "type": rel.get("type"),
                    "description": rel.get("description"),
                    "chapter_id": rel.get("chapter_id"),
                }
            )
            if len(selected) >= max_edges:
                break
        else:
            rejected.append({"relation_id": rel.get("relation_id"), "reason": "outside_entity_scope"})

    return {
        "selected_items": selected,
        "rejected_items": rejected[:30],
        "reason": "limited relation traversal",
    }
