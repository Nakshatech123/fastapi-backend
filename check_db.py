from database import get_connection

# Check PostgreSQL database
try:
    with get_connection() as conn:
        with conn.cursor() as cursor:
            print("=== Database Tables ===")
            cursor.execute("""
                SELECT table_name 
                FROM information_schema.tables 
                WHERE table_schema = 'public'
            """)
            tables = cursor.fetchall()
            print("Tables:", [table[0] for table in tables])

            print("\n=== Videos Table ===")
            try:
                cursor.execute("SELECT COUNT(*) FROM videos")
                count = cursor.fetchone()[0]
                print(f"Total videos in DB: {count}")
                
                cursor.execute("SELECT * FROM videos LIMIT 5")
                videos = cursor.fetchall()
                print("Sample videos:", videos)
            except Exception as e:
                print(f"Error accessing videos table: {e}")

            print("\n=== Users Table ===")
            try:
                cursor.execute("SELECT COUNT(*) FROM users")
                user_count = cursor.fetchone()[0]
                print(f"Total users in DB: {user_count}")
            except Exception as e:
                print(f"Error accessing users table: {e}")

except Exception as e:
    print(f"Database connection error: {e}")
