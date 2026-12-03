"""Static source assembly, not a runtime module embedding or eval."""
from pathlib import Path
import difflib
root=Path(__file__).resolve().parent
old=(root/'baseline_v017/spiral_opt.py').read_text()
a=old.index('def minimize_terminal_reuse_1d(')
b=old.index('\ndef _cli():',a)
runner=old[a:b]
runner=runner.replace('def minimize_terminal_reuse_1d(', 'def minimize_compact_terminal_1d(', 1)
runner=runner.replace('manager=_TerminalSessionReuse(enabled=session_reuse,oracle=oracle)', 'manager=_CompactTerminalSessionReuse(enabled=session_reuse,oracle=oracle)')
runner=runner.replace('''                manager.execute(state,reason,polisher,units,contract,requested_gap,
                    tail_number=len(tail)+1)''','''                if manager.scope is None:
                    manager.bind(state,polisher,units,contract,requested_gap)
                manager.execute(state,reason,tail_number=len(tail)+1)''')
runner=runner.replace('    logical=_state_result(state,include_queries=trace)', '    manager.finish_reports(state)\n    logical=_state_result(state,include_queries=trace)')
runner=runner.replace('version=SESSION_REPLAY_VERSION,','version=COMPACT_REPLAY_VERSION,')
runner=runner.replace('cached_terminal_entries=len(manager.entries),','cached_terminal_entries=int(manager.entry is not None),\n        fixed_scope_builds=manager.scope_builds,\n        fixed_scope_sha256=manager.scope.digest if manager.scope else None,')
runner=runner.replace('"""Opt-in exact reuse of completed no-op tail sessions; prior APIs unchanged.', '"""Compact fixed-scope version of exact completed-noop reuse; older APIs unchanged.')
runner=runner.replace('    No saved work is reinvested. Logical derivative counts are retained for parity;', '    One owned numerical scope is fixed at tail entry. Query hashes and counters\n    are updated from verified cached transcripts. Report detachment is paid before\n    this API returns. No saved work is reinvested. Logical counts are retained;')
assert 'manager.entries' not in runner and 'manager.execute(state,reason,polisher' not in runner
ext=(root/'compact_extension.txt').read_text()
new=old[:b]+'\n'+ext+'\n'+runner+old[b:]
(root/'spiral_opt.py').write_text(new)
(root/'SOURCE_DIFF.patch').write_text(''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile='v0.17/spiral_opt.py',tofile='v0.18/spiral_opt.py')))
print('Written',len(new),'characters')
