import sqlite3

connection = sqlite3.connect("cv.db")
cursor = connection.cursor()

try:
    cursor.execute("ALTER TABLE user_data ADD COLUMN Phone TEXT")
    cursor.execute("ALTER TABLE user_data ADD COLUMN Education_level TEXT")
    cursor.execute("ALTER TABLE user_data ADD COLUMN Total_skills INTEGER")
    cursor.execute("ALTER TABLE user_data ADD COLUMN Skills_match_percentage REAL")
    cursor.execute("ALTER TABLE user_data ADD COLUMN Resume_filename TEXT")
    connection.commit()
    print("Database updated successfully!")
except Exception as e:
    print(f"Error: {e}")
finally:
    connection.close()