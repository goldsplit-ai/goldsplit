"""Validate the sealed multi-turn token replay slice before commissioning starts any engines."""
import ast,json,sys
from pathlib import Path
from goldsplit.eval.agent_replay import window_sessions
from goldsplit.eval.agent_slice import load_slice_manifest
module=Path(sys.argv[1]);tree=ast.parse(module.read_text())
settings=next(ast.literal_eval(node.value) for node in tree.body if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='REPLAY_SETTINGS' for t in node.targets))
manifest=load_slice_manifest(Path(settings['manifest_path']));assert manifest.digest==settings['slice_digest']
assert manifest.loader=='multi_turn_tokens',f'Unsupported replay slice loader: {manifest.loader!r}'
load=settings['load'];loads=tuple(sorted(load,reverse=True)) if type(load) is list else (load,)
sealed=tuple(sorted(((int(k),int(v)) for k,v in settings.get('load_sessions',{}).items()),reverse=True))
# The evaluator's own count of sessions and turns per load, so a green preflight names the work that will run.
expected={item:manifest.expected_work(*row) for item,row in window_sessions(manifest.max_load,loads,sealed).items()}
print(json.dumps({'slice_digest':manifest.digest,'loader':manifest.loader,'selected_sessions':{str(k):len(v) for k,v in expected.items()},'sealed_turns':{str(k):sum(map(sum,v.values())) for k,v in expected.items()},'cpu_preflight_only':True}))
