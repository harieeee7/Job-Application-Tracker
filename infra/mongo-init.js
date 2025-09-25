// MongoDB initialization script
db = db.getSiblingDB('careersync');

// Create users collection
db.createCollection('users');

// Create email_jobs collection
db.createCollection('email_jobs');

// Create training_data collection
db.createCollection('training_data');

// Create status_aggregations collection
db.createCollection('status_aggregations');

// Create indexes for better performance
db.users.createIndex({ "email": 1 }, { unique: true });
db.email_jobs.createIndex({ "user_id": 1, "message_id": 1 }, { unique: true });
db.email_jobs.createIndex({ "user_id": 1, "received_date": -1 });
db.email_jobs.createIndex({ "user_id": 1, "status": 1 });
db.email_jobs.createIndex({ "user_id": 1, "company": 1 });
db.training_data.createIndex({ "text": 1, "label": 1 });

print('Database initialization completed.');