#!/usr/bin/env python3
"""Test if app imports correctly"""

import sys
sys.path.insert(0, '.')

try:
    from app import app
    print("✅ SUCCESS: App imported!")
    endpoint_count = len([r for r in app.routes])
    print(f"✅ Total endpoints: {endpoint_count}")
    print("\n📋 Endpoint list:")
    for route in app.routes:
        if hasattr(route, 'path'):
            print(f"   - {route.path}")
except Exception as e:
    print(f"❌ ERROR: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()
