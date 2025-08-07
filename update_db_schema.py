from database import get_connection

def update_models_table():
    """Add project_type column to existing models table"""
    with get_connection() as conn:
        with conn.cursor() as cursor:
            # Check if project_type column exists
            cursor.execute("""
                SELECT column_name 
                FROM information_schema.columns 
                WHERE table_name = 'models' AND column_name = 'project_type'
            """)
            column_exists = cursor.fetchone()
            
            if not column_exists:
                # Add project_type column
                cursor.execute("ALTER TABLE models ADD COLUMN project_type TEXT")
                print("Added project_type column to models table")
            else:
                print("project_type column already exists")
            
            # Clear existing data to start fresh
            cursor.execute("DELETE FROM models WHERE created_by = 'system'")
            print("Cleared existing system models")
            
            conn.commit()

if __name__ == "__main__":
    update_models_table()
