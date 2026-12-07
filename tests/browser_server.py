import os
from tempfile import TemporaryDirectory

import uvicorn

with TemporaryDirectory(prefix="retinacare-browser-") as data:
    os.environ.update(RETINACARE_DATA_DIR=data, RETINACARE_DEMO="true",
                      RETINACARE_ADMIN_EMAIL="admin@example.test",
                      RETINACARE_DEV_RESET="true", RETINACARE_SECURE_COOKIE="false",
                      RETINACARE_CNN_CHECKPOINT="", RETINACARE_DINO_CHECKPOINT="",
                      RETINACARE_USE_ENHANCED_FOR_INFERENCE="false",
                      RETINACARE_FRONTEND_ORIGIN="http://127.0.0.1:5174")
    from backend.auth import password_hash
    from backend.db import Session, User, engine, initialize
    initialize()
    with Session() as db:
        db.add(User(email="admin@example.test", name="Browser test admin", role="admin",
                    password=password_hash(os.environ["RETINACARE_TEST_PASSWORD"])))
        db.commit()
    try:
        uvicorn.run("backend.main:app", host="127.0.0.1", port=8001, access_log=False)
    finally:
        engine.dispose()
