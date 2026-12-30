import json
import tempfile
from pathlib import Path
from audit_split import audit

folder = Path(__file__).resolve().parent
manifest = folder / 'synthetic_split.csv'
flags = folder / 'synthetic_flags.csv'
example = audit(manifest, flags, key_type='case', complete=True)
assert example == json.loads((folder / 'expected.json').read_text())
pairs = example['comparisons']
t = pairs['train_vs_test']
assert t['shared_known_keys'] == t['shared_keys_without_same_key_flag'] == 1
assert t['observed_flagged_pairs'] == t['observed_flags_by_key_relation']['different_keys'] == 1
assert t['images_with_missing_keys'] == 1
assert pairs['validation_vs_test']['observed_flags_by_key_relation']['unknown_key'] == 1
assert pairs['train_vs_validation']['observed_flagged_pairs'] == 0
assert audit(manifest)['comparisons']['train_vs_test']['observed_flagged_pairs'] is None
assert audit(manifest, flags)['comparisons']['train_vs_test']['shared_keys_without_same_key_flag'] is None
with tempfile.TemporaryDirectory() as tmp:
    m, f = Path(tmp) / 'm.csv', Path(tmp) / 'f.csv'
    m.write_text('image_key,unit_key,partition\na,A,train\nb,B,train\nc,A,test\n')
    f.write_text('image_a,image_b\n')
    r = audit(m, f, complete=True)['comparisons']['train_vs_test']
    assert r['observed_flagged_pairs'] == 0 and r['shared_keys_without_same_key_flag'] == 1
    f.write_text('image_a,image_b\na,c\nc,a\n')
    r = audit(m, f, key_type='patient', complete=True)['comparisons']['train_vs_test']
    assert r['observed_flagged_pairs'] == 1 and r['shared_keys_without_same_key_flag'] == 0
    for bad in ['a,a', 'a,x', 'a,b']:
        f.write_text('image_a,image_b\n' + bad + '\n')
        try:
            audit(m, f)
        except ValueError:
            continue
        raise AssertionError('Bad flag accepted')
    for bad in ['a,B,test', 'd,B,holdout', 'd, B,test', ',A,test']:
        m.write_text(manifest.read_text() + bad + '\n')
        try:
            audit(m)
        except ValueError:
            continue
        raise AssertionError('Bad record accepted')
print('Synthetic checks passed')
