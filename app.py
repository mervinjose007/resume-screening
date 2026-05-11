
import streamlit as st
import pandas as pd
import base64
import random
import time
import datetime
import os
import re
import pdfplumber
from streamlit_tags import st_tags
from PIL import Image
import sqlite3
from Courses import (
    ds_course, web_course, android_course, ios_course, uiux_course,
    resume_videos, interview_videos
)
import plotly.express as px
import plotly.graph_objects as go
import spacy
from spacy.matcher import PhraseMatcher
import nltk
from collections import Counter
import hashlib

try:
    nltk.data.find('corpora/stopwords')
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('stopwords')
    nltk.download('punkt')

@st.cache_resource
def load_spacy_model():
    try:
        return spacy.load('en_core_web_sm')
    except:
        st.error("Please install spaCy model: `python -m spacy download en_core_web_sm`")
        return None

nlp = load_spacy_model()

os.makedirs("./Uploaded_Resumes", exist_ok=True)
os.makedirs("./Logo", exist_ok=True)

connection = sqlite3.connect("cv.db", check_same_thread=False)
cursor = connection.cursor()
cursor.execute("""
CREATE TABLE IF NOT EXISTS user_data (
    ID INTEGER PRIMARY KEY AUTOINCREMENT,
    Name TEXT NOT NULL,
    Email_ID TEXT NOT NULL,
    Phone TEXT,
    resume_score INTEGER NOT NULL,
    Timestamp TEXT NOT NULL,
    Page_no INTEGER NOT NULL,
    Predicted_Field TEXT NOT NULL,
    User_level TEXT NOT NULL,
    Education_level TEXT,
    Total_skills INTEGER,
    Actual_skills TEXT NOT NULL,
    Recommended_skills TEXT NOT NULL,
    Recommended_courses TEXT NOT NULL,
    Skills_match_percentage REAL,
    Resume_filename TEXT
);
""")
cursor.execute("""
CREATE TABLE IF NOT EXISTS analytics (
    ID INTEGER PRIMARY KEY AUTOINCREMENT,
    Date TEXT NOT NULL,
    Total_resumes INTEGER,
    Avg_score REAL,
    Most_common_field TEXT,
    Timestamp TEXT NOT NULL
);
""")
connection.commit()

def insert_data(name, email, phone, res_score, timestamp, no_of_pages,
                reco_field, cand_level, education, total_skills, skills,
                recommended_skills, courses, match_percentage, filename):
    insert_sql = """
    INSERT INTO user_data
    (Name, Email_ID, Phone, resume_score, Timestamp, Page_no,
     Predicted_Field, User_level, Education_level, Total_skills, Actual_skills,
     Recommended_skills, Recommended_courses, Skills_match_percentage, Resume_filename)
    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
    """
    rec_values = (
        name, email, phone, res_score, timestamp, no_of_pages,
        reco_field, cand_level, education, total_skills, skills,
        recommended_skills, courses, match_percentage, filename
    )
    cursor.execute(insert_sql, rec_values)
    connection.commit()

def extract_text_from_pdf(pdf_path):
    try:
        text = ""
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        return text
    except Exception as e:
        st.error(f"Error extracting PDF text: {str(e)}")
        return "" 

def extract_name_with_nlp(text, doc):
    first_part = text[:800]
    doc_first = nlp(first_part) if nlp else None
    if doc_first:
        for ent in doc_first.ents:
            if ent.label_ == 'PERSON':
                name = ent.text.strip()
                if (2 < len(name) < 50 and not any(char.isdigit() for char in name) and'@' not in name):
                    return name
    lines = text.split('\n')
    for line in lines[:8]:
        line = line.strip()
        if (2 < len(line) < 50 and 
            len(line.split()) <= 4 and
            '@' not in line and 
            not re.search(r'\d{3}[-.\s]?\d{3}', line)):
            exclude_words = ['resume', 'cv', 'curriculum', 'vitae', 'profile', 'objective']
            if not any(word in line.lower() for word in exclude_words):
                return line
    
    return "Candidate"


def extract_email(text):
    email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
    emails = re.findall(email_pattern, text)
    for email in emails:
        if len(email) < 100: 
            return email
    return "N/A"       

def extract_phone(text):
    patterns = [
        r'(\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}',
        r'\+?\d{1,3}[-.\s]?\d{10}',
        r'\d{10}',
    ]
    for pattern in patterns:
        phones = re.findall(pattern, text)
        if phones:
            phone = phones[0] if isinstance(phones[0], str) else ''.join(phones[0])
            return phone.strip()
    return "N/A"
def extract_skills_with_nlp(text, doc):
    skills_db = {
        'programming_languages': [
            'Python', 'Java', 'JavaScript', 'C++', 'C#', 'C', 'Ruby', 'PHP', 
            'Swift', 'Kotlin', 'Go', 'Rust', 'TypeScript', 'Scala', 'R',
            'Perl', 'Objective-C', 'Dart', 'Julia', 'MATLAB', 'VBA', 'Assembly',
            'Haskell', 'Elixir', 'Clojure', 'F#', 'Groovy', 'Lua'
        ],
        'web_frontend': [
            'HTML', 'HTML5', 'CSS', 'CSS3', 'React', 'React.js', 'Angular', 'Vue.js', 
            'jQuery', 'Bootstrap', 'Tailwind CSS', 'Sass', 'LESS', 'Webpack',
            'Redux', 'Next.js', 'Nuxt.js', 'Gatsby', 'Svelte', 'Ember.js',
            'Material-UI', 'Ant Design', 'Chakra UI'
        ],
        'web_backend': [
            'Node.js', 'Express.js', 'Django', 'Flask', 'FastAPI', 'Spring Boot', 
            'ASP.NET', 'Laravel', 'Ruby on Rails', 'Symfony', 'NestJS',
            'Koa', 'Hapi.js', 'Strapi', 'GraphQL', 'REST API', 'gRPC'
        ],
        'mobile_development': [
            'Android', 'iOS', 'Flutter', 'React Native', 'Xamarin', 
            'SwiftUI', 'Jetpack Compose', 'Ionic', 'Cordova', 'Capacitor',
            'Kotlin Multiplatform', 'NativeScript'
        ],
        'data_science_ml_ai': [
            'Machine Learning', 'Deep Learning', 'Neural Networks', 'NLP',
            'Natural Language Processing', 'Computer Vision', 'TensorFlow', 
            'PyTorch', 'Keras', 'Scikit-learn', 'Pandas', 'NumPy', 'SciPy', 
            'Matplotlib', 'Seaborn', 'Plotly', 'Data Analysis', 'Data Visualization',
            'Statistical Analysis', 'Predictive Modeling', 'Feature Engineering',
            'Model Deployment', 'MLOps', 'OpenCV', 'YOLO', 'Transformer Models',
            'BERT', 'GPT', 'LangChain', 'Hugging Face', 'XGBoost', 'LightGBM',
            'Time Series Analysis', 'A/B Testing', 'Reinforcement Learning'
        ],
        'databases': [
            'SQL', 'MySQL', 'PostgreSQL', 'MongoDB', 'Redis', 'Cassandra',
            'Oracle', 'SQL Server', 'SQLite', 'DynamoDB', 'Firebase',
            'Elasticsearch', 'Neo4j', 'CouchDB', 'MariaDB', 'ClickHouse',
            'Snowflake', 'BigQuery', 'Apache Hive', 'HBase', 'InfluxDB'
        ],
        'cloud_platforms': [
            'AWS', 'Amazon Web Services', 'Azure', 'Microsoft Azure', 
            'Google Cloud', 'GCP', 'Google Cloud Platform', 'Heroku', 
            'DigitalOcean', 'Linode', 'Oracle Cloud', 'IBM Cloud',
            'Alibaba Cloud', 'Vercel', 'Netlify', 'Cloudflare'
        ],
        'devops_tools': [
            'Docker', 'Kubernetes', 'Jenkins', 'CI/CD', 'Git', 'GitHub', 
            'GitLab', 'Bitbucket', 'Terraform', 'Ansible', 'Chef', 'Puppet',
            'CircleCI', 'Travis CI', 'GitHub Actions', 'ArgoCD', 'Helm',
            'Prometheus', 'Grafana', 'ELK Stack', 'Datadog', 'New Relic'
        ],
        'design_tools': [
            'Figma', 'Adobe XD', 'Sketch', 'InVision', 'Photoshop', 
            'Adobe Photoshop', 'Illustrator', 'Adobe Illustrator',
            'After Effects', 'Premiere Pro', 'InDesign', 'Canva',
            'UI/UX', 'UX Design', 'UI Design', 'Wireframing', 'Prototyping', 
            'User Research', 'Usability Testing', 'Design Thinking'
        ],
        'frameworks_libraries': [
            'TensorFlow.js', 'D3.js', 'Three.js', 'Chart.js', 'Lodash',
            'Moment.js', 'Axios', 'Socket.io', 'Express', 'Passport.js'
        ],
        'testing_qa': [
            'Selenium', 'JUnit', 'Jest', 'Mocha', 'Chai', 'Cypress',
            'Postman', 'Pytest', 'TestNG', 'Cucumber', 'Jasmine',
            'Unit Testing', 'Integration Testing', 'E2E Testing',
            'Test Automation', 'Quality Assurance', 'QA'
        ],
        'methodologies': [
            'Agile', 'Scrum', 'Kanban', 'DevOps', 'Waterfall', 'SAFe',
            'Lean', 'Six Sigma', 'JIRA', 'Confluence', 'Trello', 'Asana'
        ],
        'operating_systems': [
            'Linux', 'Unix', 'Ubuntu', 'Windows', 'macOS', 'CentOS',
            'Debian', 'Red Hat', 'Fedora', 'Bash', 'Shell Scripting', 'PowerShell'
        ],
        'other_technical': [
            'Microservices', 'API Development', 'Blockchain', 'Web3',
            'Ethereum', 'Solidity', 'Smart Contracts', 'NFT',
            'Cybersecurity', 'Penetration Testing', 'OWASP',
            'ETL', 'Data Warehousing', 'Big Data', 'Apache Spark',
            'Hadoop', 'Kafka', 'RabbitMQ', 'Message Queue',
            'OAuth', 'JWT', 'WebSockets', 'Serverless', 'Lambda'
        ]
    }
    all_skills = []
    for category_skills in skills_db.values():
        all_skills.extend(category_skills)
    if not nlp:
        return []  
    matcher = PhraseMatcher(nlp.vocab, attr='LOWER')
    patterns = [nlp.make_doc(skill) for skill in all_skills]  
    matcher = PhraseMatcher(nlp.vocab, attr='LOWER')
    patterns = [nlp.make_doc(skill) for skill in all_skills]
    matcher.add("SKILLS", patterns)
    matches = matcher(doc)
    found_skills = set()
    for match_id, start, end in matches:
        skill = doc[start:end].text
        found_skills.add(skill)
    text_lower = text.lower()
    for skill in all_skills:
        skill_pattern = re.escape(skill.lower())
        if re.search(r'\b' + skill_pattern + r'\b', text_lower):
            found_skills.add(skill)
    return sorted(list(found_skills)) 
def extract_experience_years(text):
    patterns = [
        r'(\d+)\+?\s*(?:years?|yrs?)\s*(?:of)?\s*experience',
        r'experience\s*(?:of)?\s*(\d+)\+?\s*(?:years?|yrs?)',
        r'(\d+)\+?\s*(?:years?|yrs?)\s*in\s*\w+',]
    for pattern in patterns:
        matches = re.findall(pattern, text.lower())
        if matches:
            return int(matches[0])
    return 0  
def extract_education_level(text, doc):
    education_levels = {
        'PhD': ['phd', 'ph.d', 'doctorate', 'doctoral', 'doctor of philosophy'],
        'Masters': ['masters', 'master', 'm.s', 'msc', 'm.sc', 'mba', 'm.tech', 'mtech', 'mca', 'm.e'],
        'Bachelors': ['bachelors', 'bachelor', 'b.s', 'bsc', 'b.sc', 'b.tech', 'btech', 'b.e', 'be', 'bca', 'b.a', 'ba'],
        'Diploma': ['diploma', 'associate'],
        'High School': ['high school', '12th', 'intermediate', 'higher secondary']
    }
    text_lower = text.lower()
    for level, keywords in education_levels.items():
        for keyword in keywords:
            if re.search(r'\b' + re.escape(keyword) + r'\b', text_lower):
                return level
    return "Not Specified"
def get_page_count(pdf_path):
    try:
        with pdfplumber.open(pdf_path) as pdf:
            return len(pdf.pages)
    except:
        return 1
def calculate_resume_score(resume_data, recommended_skills):
    score = 0
    factors = {}
    if resume_data['skills'] and recommended_skills:
        matched = len(set(s.lower() for s in resume_data['skills']) & 
                      set(s.lower() for s in recommended_skills))
        skills_score = min(35, (matched / len(recommended_skills)) * 35)
        score += skills_score
        factors['Skills Match'] = f"{skills_score:.1f}/35"
    skill_count = len(resume_data['skills'])
    if skill_count >= 15:
        quantity_score = 15
    elif skill_count >= 10:
        quantity_score = 12
    elif skill_count >= 5:
        quantity_score = 8
    else:
        quantity_score = min(skill_count * 1.5, 5)
    score += quantity_score
    factors['Skills Quantity'] = f"{quantity_score:.1f}/15"
    contact_score = 0
    if resume_data['email'] != "N/A":
        contact_score += 10
    if resume_data['mobile_number'] != "N/A":
        contact_score += 10
    score += contact_score
    factors['Contact Info'] = f"{contact_score}/20"
    pages = resume_data['no_of_pages']
    if pages == 1:
        length_score = 10
    elif pages == 2:
        length_score = 15
    elif pages == 3:
        length_score = 12
    else:
        length_score = 5
    score += length_score
    factors['Resume Length'] = f"{length_score}/15"
    if resume_data['name'] != "Candidate":
        score += 5
        factors['Name Present'] = "5/5"
    else:
        factors['Name Present'] = "0/5"
    education = resume_data.get('education_level', 'Not Specified')
    education_scores = {
        'PhD': 10,
        'Masters': 9,
        'Bachelors': 8,
        'Diploma': 6,
        'High School': 4,
        'Not Specified': 0
    }
    edu_score = education_scores.get(education, 0)
    score += edu_score
    factors['Education'] = f"{edu_score}/10"
    return min(100, round(score)), factors
def parse_resume(pdf_path):
    text = extract_text_from_pdf(pdf_path)
    if not text or not nlp:
        return None
    doc = nlp(text[:100000])
    resume_data = {
    'name': extract_name_with_nlp(text, doc),
    'email': extract_email(text),
    'mobile_number': extract_phone(text),
    'skills': extract_skills_with_nlp(text, doc),
    'no_of_pages': get_page_count(pdf_path),
    'education_level': extract_education_level(text, doc),
    'experience_years': extract_experience_years(text)
    }
    return resume_data
def get_table_download_link(df, filename, text):
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    href = f'<a href="data:file/csv;base64,{b64}" download="{filename}">{text}</a>'
    return href
def show_pdf(file_path):
    with open(file_path, "rb") as f:
        base64_pdf = base64.b64encode(f.read()).decode("utf-8")
    pdf_display = f"""
    <iframe src="data:application/pdf;base64,{base64_pdf}"
    width="100%" height="1000" style="border: none;"></iframe>
    """
    st.markdown(pdf_display, unsafe_allow_html=True)
def course_recommender(course_list):
    st.subheader("Personalized Learning Path")
    rec_course = []
    no_of_reco = st.slider('Number of Course Recommendations:', 1, 10, 5, key='course_slider')
    random.shuffle(course_list)
    st.markdown(" Recommended Courses")
    for i, (c_name, c_link) in enumerate(course_list[:no_of_reco], start=1):
        st.markdown(f"{i}.[{c_name}]({c_link})")
        rec_course.append(c_name)
    return rec_course    
st.set_page_config(
    page_title="AI Resume Analyzer ",
    layout="wide",
    initial_sidebar_state="expanded"
)
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        padding: 1rem 0;
    }
    .subtitle {
        text-align: center;
        color: #666;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
    }
</style>
""", unsafe_allow_html=True)
def run():
    try:
        img = Image.open("./Logo/logo2.png")
        col1, col2, col3 = st.columns([1,2,1])
        with col2:
            st.image(img, width=250)
    except:
        pass
    st.markdown('<h1 class="main-header">AI Resume Analyzer Pro</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Enterprise-Grade Resume Screening & Talent Analytics Platform</p>', unsafe_allow_html=True)
    st.sidebar.markdown("Navigation")
    choice = st.sidebar.selectbox(
    "Select Portal:", 
    ["Candidate Portal", "Recruiter Dashboard"],)
    st.sidebar.markdown("Features")
    st.sidebar.markdown("""
    - AI-Powered NLP Analysis
    - 200+ Skills Detection
    - Smart Field Prediction
    - Resume Scoring Algorithm
    - Learning Path Recommendations
    - Analytics Dashboard
    """)
    if choice == "Candidate Portal":
        st.header(" Resume Analysis Portal")
        st.markdown("Upload your resume for comprehensive AI-powered analysis and personalized recommendations")
        col1, col2 = st.columns([1, 1])
        with col1:
            st.subheader("Upload Resume")
            pdf_file = st.file_uploader(
                "Choose your Resume (PDF format)", 
                type=["pdf"],
                help="Upload a PDF version of your resume for analysis")
            if pdf_file is not None:
                save_path = "./Uploaded_Resumes/" + pdf_file.name
                with open(save_path, "wb") as f:
                    f.write(pdf_file.getbuffer())
                st.success("Resume uploaded successfully!")
                show_pdf(save_path)
         
        with col2:
            if pdf_file is not None:
                with st.spinner('Analyzing resume with AI/ML algorithms...'):
                    resume_data = parse_resume(save_path)
                if resume_data and resume_data['skills']:
                    st.success("Analysis Complete!")   
                    st.markdown("Candidate Information")
                    info_cols = st.columns(2)
                    with info_cols[0]:
                        st.metric("Name", resume_data.get('name', 'N/A'))
                        st.metric("Email", resume_data.get('email', 'N/A'))
                    with info_cols[1]:
                        st.metric("Phone", resume_data.get('mobile_number', 'N/A'))
                        st.metric("Pages", resume_data.get('no_of_pages', 1))
                    st.metric(" Education", resume_data.get('education_level', 'Not Specified')) 
                    cand_level= ''
                    pages = resume_data.get('no_of_pages',1)
                    exp_years = resume_data.get('experience_years', 0)
                    if exp_years >= 5 or pages >= 3:
                        cand_level = "Experienced"
                        st.success("Experience Level: Senior / Experienced Professional")
                    elif exp_years >= 2 or pages == 2:
                        cand_level = "Intermediate"
                        st.info("Experience Level: Mid-Level Professional")
                    else:
                        cand_level = "Fresher"
                        st.warning("Experience Level: Entry-Level / Fresher") 

                    st.markdown(" Detected Skills")
                    st.metric("Total Skills Found", len(resume_data.get('skills', [])))   
                    keywords = st_tags(
                        label='Skills Extracted via NLP',
                        text='All technical skills found in your resume',
                        value=resume_data.get('skills', []),
                        key='skills_display'
                    )  
                    st.markdown(" Career Field Analysis")
                    field_keywords = {
                        'Data Science & ML': ['tensorflow', 'keras', 'pytorch', 'machine learning', 'deep learning', 
                                              'data science', 'pandas', 'numpy', 'scikit-learn', 'data analysis', 
                                              'statistical analysis', 'nlp', 'computer vision', 'opencv', 'bert', 
                                              'transformers', 'mlops', 'feature engineering'],
                        
                        'Web Development': ['react', 'angular', 'vue.js', 'node.js', 'express.js', 'django', 
                                           'flask', 'html', 'css', 'javascript', 'typescript', 'next.js', 
                                           'graphql', 'rest api', 'redux', 'bootstrap', 'tailwind'],
                        
                        'Mobile Development': ['android', 'ios', 'flutter', 'react native', 'kotlin', 'swift', 
                                              'swiftui', 'jetpack compose', 'xamarin'],
                        
                        'DevOps & Cloud': ['aws', 'azure', 'gcp', 'docker', 'kubernetes', 'jenkins', 'ci/cd', 
                                          'terraform', 'ansible', 'devops', 'linux', 'prometheus', 'grafana'],
                        
                        'UI/UX Design': ['figma', 'adobe xd', 'sketch', 'ui/ux', 'wireframing', 'prototyping', 
                                        'user research', 'photoshop', 'illustrator', 'design thinking']
                    }
                    field_scores = {}
                    user_skills_lower = [s.lower() for s in resume_data.get('skills', [])]
                    for field, keywords in field_keywords.items():
                        matches = sum(1 for skill in user_skills_lower if any(kw in skill for kw in keywords))
                        field_scores[field] = matches
                    if max(field_scores.values()) > 0:
                        reco_field = max(field_scores, key=field_scores.get)
                        match_percentage = (field_scores[reco_field] / len(field_keywords[reco_field])) * 100
                        st.success(f"Predicted Field:{reco_field}")
                        st.progress(min(match_percentage / 100, 1.0))
                        st.caption(f"Match Confidence: {min(match_percentage, 100):.1f}%")
                        skill_recommendations = {
                            'Data Science & ML': ['Data Visualization', 'Statistical Modeling', 'A/B Testing', 
                                                 'MLOps', 'TensorFlow', 'PyTorch', 'SQL', 'Big Data', 'Spark'],
                            'Web Development': ['React', 'Node.js', 'TypeScript', 'GraphQL', 'Docker', 
                                              'REST API', 'MongoDB', 'Redis', 'Webpack'],
                            'Mobile Development': ['Flutter', 'Kotlin', 'Swift', 'React Native', 'Firebase', 
                                                  'API Integration', 'Material Design', 'Push Notifications'],
                            'DevOps & Cloud': ['Kubernetes', 'Docker', 'Terraform', 'AWS', 'CI/CD', 
                                             'Monitoring', 'Logging', 'Security', 'Networking'],
                            'UI/UX Design': ['Figma', 'User Research', 'Wireframing', 'Prototyping', 
                                           'Design Systems', 'Accessibility', 'Usability Testing']
                        }
                        recommended_skills = skill_recommendations.get(reco_field, [])
                        st.markdown("Recommended Skills to Learn")
                        st_tags(
                            label='Skills Gap Analysis',
                            text='Based on industry standards for your field',
                            value=recommended_skills,
                            key='recommended_skills')
                        course_mapping = {
                            'Data Science & ML': ds_course,
                            'Web Development': web_course,
                            'Mobile Development': android_course if 'android' in user_skills_lower else ios_course,
                            'UI/UX Design': uiux_course
                        }
                        
                        rec_course = course_recommender(course_mapping.get(reco_field, web_course))
                        
                    else:
                        st.warning("Unable to predict specific field. Add more technical skills to your resume.")
                        reco_field = 'General'
                        recommended_skills = []
                        rec_course = []
                        match_percentage = 0
                    st.markdown("Resume Score Analysis")  
                    resume_score, score_factors = calculate_resume_score(resume_data, recommended_skills)
                    score_col1, score_col2 = st.columns([1, 2])
                    with score_col1:
                        if resume_score >= 80:
                            color = "green"
                            rating = "Excellent"
                        elif resume_score >= 60:
                            color = "blue"
                            rating = "Good"
                        elif resume_score >= 40:
                            color = "orange"
                            rating = "Average"
                        else:
                            color = "red"
                            rating = "Needs Improvement"
                        
                        st.markdown(f"{resume_score}/100")
                        st.markdown(f"Rating:{rating}")
                        st.progress(resume_score / 100)
                    
                    with score_col2:
                        st.markdown("Score Breakdown")
                        for factor, score_val in score_factors.items():
                            st.markdown(f"- {factor}:{score_val}")
                    st.markdown("Improvement Suggestions")
                    suggestions = []
                    if resume_data['email'] == "N/A":
                        suggestions.append("➤ Add a professional email address")
                    if resume_data['mobile_number'] == "N/A":
                        suggestions.append("➤ Include contact phone number")
                    if len(resume_data['skills']) < 10:
                        suggestions.append("➤ Add more relevant technical skills")
                    if resume_data['no_of_pages'] > 3:
                        suggestions.append("➤ Consider condensing resume to 2-3 pages")
                    if match_percentage < 50:
                        suggestions.append(f"➤ Add more skills specific to {reco_field}")
                    
                    if suggestions:
                        for suggestion in suggestions:
                            st.markdown(suggestion)
                    else:
                        st.success("Your resume looks great! Keep it updated.")   
                    ts = time.time()
                    cur_date = datetime.datetime.fromtimestamp(ts).strftime('%Y-%m-%d')
                    cur_time = datetime.datetime.fromtimestamp(ts).strftime('%H:%M:%S')
                    timestamp = str(cur_date + '_' + cur_time)
                    insert_data(
                        resume_data.get('name', 'N/A'),
                        resume_data.get('email', 'N/A'),
                        resume_data.get('mobile_number', 'N/A'),
                        resume_score,
                        timestamp,
                        resume_data.get('no_of_pages', 1),
                        reco_field,
                        cand_level,
                        resume_data.get('education_level', 'Not Specified'),
                        len(resume_data.get('skills', [])),
                        str(resume_data.get('skills', [])),
                        str(recommended_skills),
                        str(rec_course),
                        round(match_percentage, 2),
                        pdf_file.name
                    )
                    st.success("Analysis saved to database!")  
                    if st.button("Download Detailed Report", type="primary"):
                        report_data = {
                            'Name': [resume_data.get('name')],
                            'Email': [resume_data.get('email')],
                            'Phone': [resume_data.get('mobile_number')],
                            'Score': [resume_score],
                            'Field': [reco_field],
                            'Level': [cand_level],
                            'Skills': [', '.join(resume_data.get('skills', []))]
                        }
                        report_df = pd.DataFrame(report_data)
                        st.download_button(
                            " Download CSV",
                            report_df.to_csv(index=False),
                            f"resume_report_{resume_data.get('name', 'candidate')}.csv",
                            "text/csv"
                        )
                elif resume_data:
                    st.error("No skills detected. Please ensure your resume contains clear technical skills.")   
    elif choice == "Recruiter Dashboard":
        st.header(" Recruiter Analytics Dashboard")
        st.markdown("Comprehensive talent analytics and candidate management system")
        with st.expander("Admin Login", expanded=True):
            col1, col2 = st.columns(2)
            with col1:
                admin_user = st.text_input("Username", key="admin_user")
            with col2:
                admin_pass = st.text_input("Password", type="password", key="admin_pass")
        if st.button(" Access Dashboard", type="primary"):
            if admin_user == "mervin" and admin_pass == "mervin@2007":
                st.success(" Authentication Successful!")     
                cursor.execute("SELECT * FROM user_data")
                data = cursor.fetchall()
                if data:
                    df = pd.DataFrame(data, columns=[
                        "ID", "Name", "Email_ID", "Phone", "Resume Score",
                        "Timestamp", "Page No", "Predicted Field",
                        "User Level", "Education Level", "Total Skills", "Actual Skills",
                        "Recommended Skills", "Recommended Courses", 
                        "Skills Match %", "Filename"
                    ])
                    
                    df["Resume Score"] = pd.to_numeric(df["Resume Score"])
                    df["Total Skills"] = pd.to_numeric(df["Total Skills"])
                    df["Skills Match %"] = pd.to_numeric(df["Skills Match %"])
                    st.markdown("Key Performance Indicators")
                    kpi_col1, kpi_col2, kpi_col3, kpi_col4 = st.columns(4)
                    
                    with kpi_col1:
                        st.metric("Total Candidates", len(df), delta=None)
                    with kpi_col2:
                        avg_score = df["Resume Score"].mean()
                        st.metric("Avg Resume Score", f"{avg_score:.1f}", delta=None)
                    with kpi_col3:
                        top_candidates = len(df[df["Resume Score"] >= 70])
                        st.metric("Top Tier (>70)", top_candidates, delta=None)
                    with kpi_col4:
                        avg_skills = df["Total Skills"].mean()
                        st.metric("Avg Skills/Resume", f"{avg_skills:.1f}", delta=None)
                    st.markdown("Candidate Filters")
                    filter_col1, filter_col2, filter_col3 = st.columns(3)
                    with filter_col1:
                        field_filter = st.multiselect(
                            "Filter by Field",
                            options=df["Predicted Field"].unique(),
                            default=df["Predicted Field"].unique()
                        )
                    with filter_col2:
                        level_filter = st.multiselect(
                            "Filter by Level",
                            options=df["User Level"].unique(),
                            default=df["User Level"].unique()
                        )
                    with filter_col3:
                        min_score = st.slider("Minimum Score", 0, 100, 0)
                    filtered_df = df[
                        (df["Predicted Field"].isin(field_filter)) &
                        (df["User Level"].isin(level_filter)) &
                        (df["Resume Score"] >= min_score)
                    ]
                    
                    st.info(f"Showing {len(filtered_df)} of {len(df)} candidates")           
                    st.markdown("Candidate Database")
                    st.dataframe(
                        filtered_df[[
                            "Name", "Email_ID", "Phone", "Resume Score", 
                            "Predicted Field", "User Level", "Total Skills", "Education Level"
                        ]],
                        use_container_width=True,
                        height=400
                    )
                    st.markdown("Export Data")
                    col1, col2 = st.columns(2)
                    with col1:
                        csv = filtered_df.to_csv(index=False)
                        st.download_button(
                            "Download Filtered Data (CSV)",
                            csv,
                            "candidates_filtered.csv",
                            "text/csv",
                            key='download-csv'
                        )
                    with col2:
                        full_csv = df.to_csv(index=False)
                        st.download_button(
                            "Download All Data (CSV)",
                            full_csv,
                            "candidates_all.csv",
                            "text/csv",
                            key='download-all'
                        ) 
                    st.markdown("Visual Analytics")
                    tab1, tab2, tab3, tab4 = st.tabs([
                        "📈 Score Distribution", 
                        "🎯 Field Analysis", 
                        "👔 Experience Levels",
                        "🎓 Education Insights"
                    ])
                    
                    with tab1:
                        fig_hist = px.histogram(
                            df, x="Resume Score", 
                            nbins=20,
                            title="Resume Score Distribution",
                            labels={"Resume Score": "Score", "count": "Number of Candidates"},
                            color_discrete_sequence=["#667eea"]
                        )
                        st.plotly_chart(fig_hist, use_container_width=True)

                        score_categories = pd.cut(
                            df["Resume Score"], 
                            bins=[0, 40, 60, 80, 100],
                            labels=["Needs Improvement", "Average", "Good", "Excellent"]
                        ).value_counts()
                        
                        fig_score_cat = px.bar(
                            x=score_categories.index,
                            y=score_categories.values,
                            title="Candidates by Score Category",
                            labels={"x": "Category", "y": "Count"},
                            color=score_categories.values,
                            color_continuous_scale="Viridis"
                        )
                        st.plotly_chart(fig_score_cat, use_container_width=True)
                    
                    with tab2:
                        col1, col2 = st.columns(2)
                        with col1:
                            field_counts = df["Predicted Field"].value_counts()
                            fig_field = px.pie(
                                values=field_counts.values,
                                names=field_counts.index,
                                title="Candidates by Field",
                                hole=0.4,
                                color_discrete_sequence=px.colors.sequential.RdBu
                            )
                            st.plotly_chart(fig_field, use_container_width=True)
                        
                        with col2:
                            avg_score_field = df.groupby("Predicted Field")["Resume Score"].mean().sort_values(ascending=False)
                            fig_avg_field = px.bar(
                                x=avg_score_field.index,
                                y=avg_score_field.values,
                                title="Average Score by Field",
                                labels={"x": "Field", "y": "Average Score"},
                                color=avg_score_field.values,
                                color_continuous_scale="Blues"
                            )
                            st.plotly_chart(fig_avg_field, use_container_width=True)
                    
                    with tab3:
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            level_counts = df["User Level"].value_counts()
                            fig_level = px.pie(
                                values=level_counts.values,
                                names=level_counts.index,
                                title="Experience Level Distribution",
                                hole=0.4,
                                color_discrete_sequence=px.colors.sequential.Greens
                            )
                            st.plotly_chart(fig_level, use_container_width=True)
                        
                        with col2:
                            fig_skills_exp = px.box(
                                df, x="User Level", y="Total Skills",
                                title="Skills Distribution by Experience Level",
                                color="User Level",
                                color_discrete_sequence=px.colors.qualitative.Set2
                            )
                            st.plotly_chart(fig_skills_exp, use_container_width=True)
                    
                    with tab4:
                        edu_counts = df["Education Level"].value_counts()
                        fig_edu = px.bar(
                            x=edu_counts.index,
                            y=edu_counts.values,
                            title="Candidates by Education Level",
                            labels={"x": "Education", "y": "Count"},
                            color=edu_counts.values,
                            color_continuous_scale="Oranges"
                        )
                        st.plotly_chart(fig_edu, use_container_width=True)
                    
            else:
                st.info("No candidate data available. Start analyzing resumes!")
            
        else:
            st.error("Invalid credentials. Please try again.")
      

if __name__ == "__main__":
    run()                        



                      
                    

                        
                          
                    
            
            
    





    
    


 



