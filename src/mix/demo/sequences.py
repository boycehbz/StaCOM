"""Representative Core4D evaluation sequences used by the recorded demos."""

DEFAULT_OBJECT_SEQUENCES = {
    'Board020': 'real_0591',
    'Box023': 'real_0294',
    'Box024': 'real_0567',
    'Bucket007': 'real_0410',
    'Desk020': 'real_0104',
    'chair022': 'real_0260',
    'stick003': 'real_0365',
}


def records_for_objects(evaluation, objects, defaults=DEFAULT_OBJECT_SEQUENCES):
    by_object = {}
    for row in evaluation:
        by_object.setdefault(row['object'], {})[row['source_id']] = row

    selected = []
    for name in dict.fromkeys(objects or defaults or sorted(by_object)):
        if name not in by_object:
            choices = ', '.join(sorted(by_object))
            raise ValueError(f'Unknown object {name!r}. Available objects: {choices}')
        sequences = by_object[name]
        source_id = defaults.get(name) or min(sequences)
        if source_id not in sequences:
            raise ValueError(f'Missing default evaluation sequence {name}/{source_id}')
        selected.append(sequences[source_id])
    return selected
