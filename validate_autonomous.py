import sys
sys.path.insert(0, '/home/user/mocap')
from zimzilla.hunt import CampaignKind
from zimzilla.config import Config
import asyncio

async def dummy_event(event):
    print(f"EVENT: {event}")

async def test_autonomous():
    cfg = Config(model="nvidia/nemotron-3.5-super-vl:free")
    # Test signature and docstring
    import inspect
    sig = inspect.signature(sys.modules['zimzilla.hunt'].run_hunt)
    print(f"Signature: {sig}")
    assert 'autonomous' in sig.parameters
    assert 'conditions' in sig.parameters
    assert 'progress_target' in sig.parameters
    assert 'timer_seconds' in sig.parameters
    assert 'clarify_questions' in sig.parameters
    assert 'resume_state' in sig.parameters
    assert 'post_discussion' in sig.parameters
    assert 'mode' in sig.parameters
    
    # Test logic (dry run)
    # We can't run the full hunt without a real agent factory and target,
    # but we can check if the function compiles and the signature matches.
    print("Signature and compilation check passed.")

if __name__ == '__main__':
    asyncio.run(test_autonomous())
