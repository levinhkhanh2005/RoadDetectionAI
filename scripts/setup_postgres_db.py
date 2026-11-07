import psycopg

conn = psycopg.connect("host=localhost port=5432 user=postgres password=123456 dbname=postgres", autocommit=True)
cur = conn.cursor()

# Check or create road_user
cur.execute("SELECT 1 FROM pg_roles WHERE rolname='road_user'")
if not cur.fetchone():
    cur.execute("CREATE USER road_user WITH PASSWORD '123456' CREATEDB SUPERUSER;")
    print("Created road_user")
else:
    cur.execute("ALTER USER road_user WITH PASSWORD '123456' CREATEDB SUPERUSER;")
    print("Updated road_user")

# Check or create road_detection database
cur.execute("SELECT 1 FROM pg_database WHERE datname='road_detection'")
if not cur.fetchone():
    cur.execute("CREATE DATABASE road_detection OWNER road_user;")
    print("Created database road_detection")
else:
    print("Database road_detection already exists")

conn.close()
print("PostgreSQL user and database setup completed successfully!")

