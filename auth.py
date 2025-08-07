from fastapi import APIRouter, HTTPException, status, Depends
from pydantic import BaseModel, EmailStr, constr
from passlib.hash import bcrypt
import psycopg2
from psycopg2.errors import UniqueViolation
from psycopg2.extras import RealDictCursor
from database import get_connection

from auth_utils import create_access_token, get_current_user

router = APIRouter()

# --- Configuration ---
SHARED_SECRET = "Nakshatech"

# --- Pydantic Models ---
class UserAuth(BaseModel):
    email: EmailStr
    password: constr(min_length=6)
    secret: str

# --- Database Setup ---
def create_user_table():
    """Ensures the users table exists in PostgreSQL."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    email TEXT PRIMARY KEY,
                    password TEXT NOT NULL,
                    profile_data JSONB DEFAULT '{}'::jsonb,
                    settings_data JSONB DEFAULT '{}'::jsonb,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
        conn.commit()

create_user_table()

# --- API Routes ---
@router.post("/register")
def register(user: UserAuth):
    """Handles new user registration."""
    if user.secret != SHARED_SECRET:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid shared key.")

    hashed_pw = bcrypt.hash(user.password)
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO users (email, password) VALUES (%s, %s)",
                    (user.email, hashed_pw)
                )
            conn.commit()
    except UniqueViolation:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="User with this email already exists.")
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))

    return {"status": "success", "message": "Registered successfully."}


@router.post("/login")
def login(user: UserAuth):
    """Handles user login and returns an access token."""
    if user.secret != SHARED_SECRET:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid shared key.")

    with get_connection() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("SELECT password FROM users WHERE email = %s", (user.email,))
            record = cur.fetchone()

            if not record or not bcrypt.verify(user.password, record["password"]):
                raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password.")

    access_token = create_access_token(data={"sub": user.email})

    return {
        "status": "success",
        "message": "Login successful.",
        "access_token": access_token,
        "token_type": "bearer"
    }


@router.get("/me")
def read_users_me(current_user: str = Depends(get_current_user)):
    """A protected route to validate a token and get the current user's email."""
    return {"email": current_user}
