import argparse
import getpass

from .auth import password_hash
from .db import Session, User, initialize
from .main import Email
from sqlalchemy import select

parser = argparse.ArgumentParser(description="Initialize the SQLite schema and optionally create a technical admin.")
parser.add_argument("--admin", metavar="EMAIL")
args = parser.parse_args()
initialize()
if args.admin:
    email = Email(email=args.admin).email
    with Session() as db:
        if db.scalar(select(User).where(User.email == email)):
            parser.error("An account with that email already exists.")
        first = getpass.getpass("Admin password (12 to 128 characters): ")
        if not 12 <= len(first) <= 128 or first != getpass.getpass("Confirm admin password: "):
            parser.error("Passwords must match and have 12 to 128 characters.")
        db.add(User(email=email, name="Technical administrator", password=password_hash(first), role="admin"))
        db.commit()
        print("Technical administrator created.")
else:
    print("SQLite schema initialized.")
