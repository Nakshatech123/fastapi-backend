from database import get_connection

def update_model_names():
    """Update model names to match the exact file names"""
    
    # Define the exact model names as they appear in the file system
    updated_models = [
        {
            "id": 5,  # National Highway Analysis
            "name": "national_highway_best",
            "model_file": "national_highway_best.pt"
        },
        {
            "id": 6,  # River & Water Body Monitoring  
            "name": "river_monitoring_best",
            "model_file": "river_monitoring_best.pt"
        },
        {
            "id": 7,  # Urban Infrastructure Analysis
            "name": "urban_infrastructure_best", 
            "model_file": "urban_infrastructure_best.pt"
        },
        {
            "id": 8,  # Forest & Environmental Survey
            "name": "forest_survey_best",
            "model_file": "forest_survey_best.pt"
        },
        {
            "id": 9,  # Construction Site Monitoring
            "name": "construction_site_best",
            "model_file": "construction_site_best.pt"
        }
    ]
    
    with get_connection() as conn:
        with conn.cursor() as cursor:
            print("Current models in database:")
            cursor.execute("SELECT id, name, model_file FROM models WHERE created_by = 'system'")
            current_models = cursor.fetchall()
            for model in current_models:
                print(f"ID: {model[0]}, Name: {model[1]}, File: {model[2]}")
            
            print("\nUpdating model names to match file names...")
            
            # Update each model name
            for model in updated_models:
                cursor.execute("""
                    UPDATE models 
                    SET name = %s
                    WHERE id = %s
                """, (model["name"], model["id"]))
                
                print(f"Updated model ID {model['id']} to name: {model['name']}")
            
            conn.commit()
            print("\nUpdated models in database:")
            cursor.execute("SELECT id, name, model_file FROM models WHERE created_by = 'system'")
            updated = cursor.fetchall()
            for model in updated:
                print(f"ID: {model[0]}, Name: {model[1]}, File: {model[2]}")

if __name__ == "__main__":
    update_model_names()
