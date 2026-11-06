"""Structural graph audit and event membership comparison (not semantic grading)."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import hashlib
from pathlib import Path


def load(path: Path) -> object:
    return json.loads(path.read_text(encoding='utf-8'))


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()] if path.exists() else []


def norm(value: str) -> str:
    return ' '.join(value.lower().replace('ё', 'е').split())


def audit(run: Path) -> dict:
    nodes = load(run / 'graph.json')['nodes']
    edges = load(run / 'relations.json')
    traces = rows(run / 'merge_decisions.jsonl')
    aliases = defaultdict(set)
    names = defaultdict(list)
    for key, node in nodes.items():
        names[norm(node['main_name'])].append(key)
        for alias in [node['main_name']] + node['alt_names']:
            aliases[norm(alias)].add(key)
    collisions = {a: sorted(ids) for a, ids in aliases.items() if len(ids) > 1}
    empty = [k for k, n in nodes.items() if not any(a['action'].strip() for a in n['actions'])]
    missing_sources = [k for k, n in nodes.items() if not any(a['source_id'] for a in n['actions'])]
    self_edges = [e for e in edges if e['key'][0] == e['key'][1]]
    orphan_edges = [e for e in edges if any(k not in nodes for k in e['key'])]
    judge_calls = [j for t in traces for j in t.get('judge_traces', [])]
    input_actions, output_actions = set(), set()
    input_relations, output_relations = set(), set()
    raw_count = 0
    for path in (run / 'results/_batch_payloads').glob('*.json'):
        payload = load(path)
        raw_count += len(payload['nodes'])
        for n in payload['nodes']:
            for a in n['actions']:
                input_actions.add((norm(a['description']), a['source_id']))
        for rel in payload['relations']:
            for d in rel['descriptions']:
                input_relations.add((norm(d['description']), d['source_id']))
    for n in nodes.values():
        for a in n['actions']:
            for sid in a['source_id']:
                output_actions.add((norm(a['action']), sid))
    for e in edges:
        for d in e['description']:
            for sid in d['source_id']:
                output_relations.add((norm(d['description']), sid))
    clusters = load(run / 'clusters.json')
    def resolve(cid: str) -> str:
        while clusters[cid]['merged_into']:
            cid = clusters[cid]['merged_into']
        return cid
    events = {}
    groups = defaultdict(list)
    for t in traces:
        if t.get('stage') == 'per_event':
            key = f"{','.join(map(str, t['source_id']))}:{t['event_idx']}"
            cid = resolve(t['assigned_cluster_id'])
            events[key] = dict(name=t['main_name'], sources=t['source_id'], cluster=cid,
                               canonical=clusters[cid]['canonical_name'], decision=t['decision_reason'])
            groups[cid].append(key)
    for key, event in events.items():
        event['group'] = sorted(groups[event['cluster']])
    summary = dict(nodes=len(nodes), character_nodes=sum(n['classification'] == 'персонаж' for n in nodes.values()),
        relation_pairs=len(edges), relation_evidence=sum(len(e['description']) for e in edges),
        raw_nodes=raw_count, aliases_with_multiple_nodes=len(collisions), duplicate_main_names=sum(len(v) > 1 for v in names.values()),
        empty_action_nodes=len(empty), nodes_without_source_evidence=len(missing_sources), self_relation_pairs=len(self_edges),
        orphan_relation_pairs=len(orphan_edges), input_unique_action_facts=len(input_actions), missing_action_facts=len(input_actions - output_actions),
        input_unique_relation_facts=len(input_relations), missing_relation_facts=len(input_relations - output_relations),
        event_judge_calls=len(judge_calls), event_judge_calls_with_profile=sum(j.get('profile_version', 0) > 0 for j in judge_calls),
        failed_event_judge_calls=sum('judge_fail_closed' in j.get('judge', {}).get('hard_conflict_flags', []) for j in judge_calls),
        repair_merges=sum(t.get('stage') == 'repair_merge' for t in traces),
        profile_updates=[t for t in traces if t.get('stage') == 'profile_update'])
    return dict(summary=summary, alias_collisions=collisions, duplicate_names={k: v for k, v in names.items() if len(v)>1},
        empty_action_nodes=empty, nodes_without_source_evidence=missing_sources, self_edges=self_edges, orphan_edges=orphan_edges,
        lost_actions=sorted(input_actions-output_actions), lost_relations=sorted(input_relations-output_relations),
        node_inventory=[dict(key=k, **n, collision_aliases=[a for a in [n['main_name']]+n['alt_names'] if norm(a) in collisions]) for k,n in nodes.items()],
        dropped_relations=rows(run / 'merge_decisions.dropped_relations.jsonl'), events=events)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--treatment', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    before, after = audit(args.baseline), audit(args.treatment)
    changes = []
    def extraction_digest(run: Path) -> str:
        digest = hashlib.sha256()
        for file in sorted((run / 'results/_batch_payloads').glob('*.json')):
            digest.update(file.name.encode('utf-8'))
            digest.update(file.read_bytes())
        return digest.hexdigest()
    comparable = extraction_digest(args.baseline) == extraction_digest(args.treatment)
    for key, event in (before['events'].items() if comparable else []):
        other = after['events'].get(key)
        if other and event['group'] != other['group']:
            changes.append(dict(event=key, before=event, after=other))
    args.output.mkdir(parents=True, exist_ok=True)
    for filename, data in [('baseline_audit.json', before), ('incremental_audit.json', after), ('membership_changes.json', changes)]:
        (args.output / filename).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    comparison = dict(before=before['summary'], after=after['summary'], event_indices_comparable=comparable, changed_memberships=len(changes) if comparable else None)
    (args.output / 'comparison.json').write_text(json.dumps(comparison, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k,v in comparison.items() if k not in ('before', 'after')}))


if __name__ == '__main__':
    main()
