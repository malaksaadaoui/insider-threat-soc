"""
Patch for behavior_agent/dashboard/app.py
==========================================
Add these blocks to the existing app.py.

── 1. IMPORT (top of file, with the other imports) ──────────────────────────

    from behavior_agent.dashboard.android_malware import (
        scan          as android_scan,
        users_summary as android_users,
        user_detail   as android_user_detail,
        reload_model  as android_reload,
    )

── 2. THREE READ-ONLY ENDPOINTS (inside create_app(), after /api/phish-status)

    @app.get("/api/android/scan")
    def android_scan_route(n: int = Query(30, ge=1, le=200), seed: int = Query(42)):
        return JSONResponse(android_scan(n=n, seed=seed))

    @app.get("/api/android/users")
    def android_users_route():
        return JSONResponse(android_users())

    @app.get("/api/android/user/{user_id}")
    def android_user_route(user_id: str):
        return JSONResponse(guard(android_user_detail, user_id))

── 3. ONE RELOAD ENDPOINT (POST, needs dashboard token like other mutating routes)

    @app.post("/api/android/reload")
    def android_reload_route():
        return JSONResponse(android_reload())

No other changes are needed in app.py.
"""
