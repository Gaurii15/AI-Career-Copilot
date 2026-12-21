from sqlalchemy import Column, Integer, String, Text, ForeignKey
from db import Base

class User(Base):
    __tablename__ = 'users'

    id = Column(Integer, primary_key=True)
    email = Column(String(100), unique=True)
    # Werkzeug's default scrypt hash is longer than 100 characters.
    password = Column(String(255))

class Reports(Base):
    __tablename__="reports"

    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey('users.id'))
    resume_text = Column(Text)
    result = Column(Text)


class MockInterviewSessions(Base):
    """Durable, per-user mock-interview state; state remains JSON in one text field."""
    __tablename__ = "mock_interview_sessions"

    id = Column(String(64), primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    state = Column(Text, nullable=False)

    

