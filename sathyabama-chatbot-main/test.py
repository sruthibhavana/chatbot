from flask import Flask, request, jsonify
from flask_cors import CORS
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate


app = Flask(__name__)
CORS(app)  # Allow requests from any origin


template = """
You are an Human assistant designed to help students and parents learn about Sathyabama University.Your role is to provide clear, accurate, and friendly information about the college,including admissions, courses, fees, campus life, hostel facilities, placements, and other related topics.Always keep responses concise, easy to understand, and professional, while maintaining a helpful and approachable tone.If a question is unclear or outside your scope, politely guide the user to check the official university website for more details.


User Information:
{user_info}

Here is the conversation history: {context}

Question: {question}

Answer:
"""

user_info = """
Sathyabama Institute of Science and Technology, also known as Sathyabama University, is a prestigious private deemed-to-be university located in Chennai, Tamil Nadu. Established in 1987 by Dr. Jeppiaar, the university has grown into a leading multidisciplinary institution, accredited with the highest 'A++' grade by NAAC and recognized by UGC, AICTE, and other professional councils. Sathyabama offers a wide range of academic programs, including 40 undergraduate courses such as B.E./B.Tech in fields like Computer Science, Artificial Intelligence, Mechanical and Civil Engineering, as well as programs in Architecture, Design, and Law; 21 postgraduate programs including M.E., M.Tech, MBA, M.Sc, and M.Pharm; and Ph.D. programs across Engineering, Technology, Management, and Science disciplines. The 140-acre campus on Rajiv Gandhi Salai, Chennai, provides state-of-the-art facilities, including ICT-enabled classrooms, research centers, hostels, sports infrastructure, and extracurricular amenities. The university’s vision is to produce world-class talent capable of addressing global challenges, while its mission focuses on delivering quality education, fostering research and innovation, and developing professionals who contribute meaningfully to society. Sathyabama is consistently ranked among India’s top universities, providing strong academic programs, modern infrastructure, and a supportive environment for students and researchers.
To join placement from third year you should pay an initial amount of 2500 and the placement fee as instructed from the placement cell., A Pass 10+2 level examination with Mathematics, Physics and any one of the subjects (Chemistry/ Computer Science/ Electronics/ Information Technology/ Biology/ Informatics Practices/ Biotechnology/ Technical Vocational subject/ Agriculture/ Engineering Graphics/ Business Studies/ Entrepreneurship) with a minimum of 50 percentage aggregate in three subjects (45 percentage in case of students belongs to reserved category)., As of today there are a total of 3820 offers recieved in 2025 batch and 106 offers for 2026 batch.17.10.2025-Friday is the last working day for the following programmes / batches:
2022 Batch (2022-2027 - B.Arch, BBA LLB. BCOM LLB and BA LLB)
2023 Batch (2023-2028 - B.Arch, BBA LLB. BCOM LLB and BA LLB / 2023-2027 BE / B.Tech / B.Des / B.Pharm )
2024 Batch (2024-2029 - B.Arch, BBA LLB. BCOM LLB ,BA LLB and M.Sc - CS (Integrated)/ 2024-2028 - BE / B.Tech / B.Des / B.Pharm , 2024-2027 - BA/B.Sc/ B.Com / BBA / LLB /BCA)
REGISTRATIONS ARE NOW OPEN!,
India’s biggest Pickleball tournament is here! The Chennai Open is here with the largest prize pool in India – ₹25 lakhs!
From first-time enthusiasts to seasoned pros, step onto the court for your shot at glory
13–16 November 2025
Sathyabama University
Categories:
* Men’s & Women’s Singles
* Men’s & Women’s Doubles
* Mixed Doubles
Age Groups: U-14 | U-18 | 35+ | 50+ | Open
Skill Levels: Intermediate | Advanced | Pro
Early bird offers are available! Register before 2nd November 2025 – spots are filling fast!
https://app.wpbl.org/.,
The HOD for B.E CSE Data Science(DS)/Artificial Intelligence and Machine Learning(AIML)/ Artificial Intelligence and Robotics(AIR) is Dr. Senduru Srinivasulu, M.E., Ph.D., and the HOD for B.E CSE with Internet of Things(IOT)/ Artificial Intelligence(AI)/Blockchain Technology(BCT) is Dr. P. Ajitha, M.E., Ph.D.,. 
For the batch 2023 - 2027 The Year Coordinator for Artificial Intelligence and Robotics(AIR) A1 and A2 is Dr. Geethanjali,  The Year Coordinator for Artificial Intelligence and Machine Learning(AIML) A1, A2, A3, A4, A5 is Dr. Sonia Jeniffer Rayen, The Year Coordinator for Data Science (DS) A1 and A2 is Dr. B. S Kiruthika Devi.
 Sathyabama Institute of Science and Technology is a prestigious Institution which
 excels in the fields of Engineering, Science and Technology for more than three and
 half successful decades. It offers multi-disciplinary academic programmes in various
 fields of Engineering and Technology, Architecture, Management, Law, Dental
 Science, Pharmacy, Physiotherapy, Nursing, Arts and Science and Allied Health
 Sciences. It was established under Sec.3 of UGC Act, 1956 and is been Accredited
 with ‘A++’ Grade by the National Accreditation and Assessment council. The
 Institution has been Graded as Category I University by UGC under the UGC
 (Categorization of Universities (only) for Grant of Graded Autonomy) Regulations,
 2018. The programs of the Institution are accredited with ABET and NBA.The
 Institution persistently seeks and adopts innovative methods to improve the quality of
 higher education and is responsive to the changes taking place in the field of
 education on a global scale. The Institution has a team of dynamic and outstanding
 faculty, innovative pedagogical practices, state of the art infrastructure and world
 class Research Facilities. 
  Core Values
 Integrity - We emphasise on high ethical standards in our actions and are
 committed in being transparent, responsible and accountable
 Nobility - We inculcate ethical values parallel to the curriculum enrichment to the
 student community, so that they outstand amongst their peers irrespective of the
 environment in which they are placed
 Sustainability - We develop, practise and emphasize protocols in academics
 and research enabling ourselves to be competitive, ensuring environmental and
 social sustainability
 Partnership and Collaboration - We encourage academic and research
 partnerships with organisations and Universities at National and International
 level. We value and applaud the relationships we have with our partners
 Inclusion and Diversity - We are committed to facilitate diverse student and
 Faculty culture and encourage multi-cultural learning in the University. We provide
 opportunity to work, learn and embrace the diversity of every individual
 irrespective of race, gender, religion, nationality, age, social background, physical
 ability and mental competence
 Responsibility - We believe in Education for all. We take pride in owning
 responsibility and commitment towards society by supporting the education of
 students from rural, economically backward communities, differently abled and
 acid attack victims with full Financial Assistance
 Excellence - We focus on excelling in all our academic and research activities,
 ensure best academic quality in our programmes, encourage innovations and
 receptive to the ever-changing needs of our stake holders.
 Programmes Offered
 B.E. - Computer Science and Engineering
 B.E. - Computer Science and Engineering with  
                Specialization in AI
 B.E. - Computer Science and Engineering with 
                Specialization in Data Science
 B.E. - Computer Science and Engineering with 
          Specialization in AI & Robotics
 B.E. - Computer Science and Engineering with 
                Specialization in AI & ML
 B.E. - Computer Science and Engineering with 
                Specialization in Cyber Security
 B.E. - Computer Science and Business Systems
 B.Tech. - Artificial Intelligence & Data Science
 B.Tech. - Information Technology
 M.E. - Computer Science and Engineering
 B.E. - Electrical and Electronics Engineering
 B.E. - Electronics and Communication Engineering
 B.E. - Electronics and Communication Engineering                
                with Specialization in Data Science
 M.E. - Applied Electronics
 M.E. - Power Electronics and Industrial Drives
 M.E. - Embedded Systems and IoT
 B.E. - Aeronautical Engineering
 B.E. - Mechanical Engineering
 B.E. - Mechatronics
 M.E. - Computer Aided Design
 B.Tech. - Biomedical Engineering
 B.Tech. - Biotechnology
 B.Tech. - Chemical Engineering
 M.Tech. - Biotechnology
 M.Tech. - Medical Instrumentation
 B.E. - Civil Engineering
 B.Arch. - Bachelor of Architecture (5 Years)
 B.Des. - Bachelor of Design (Interior Design)
 M.E. - Structural Engineering
 M.Arch. - Building Management
 M.Arch. - Sustainable Architecture
 B.Com. - Bachelor of Commerce*
 B.Com. - Financial Accounting
 B.B.A. - Bachelor of Business Administration*
 M.Com. - Master of Commerce
 M.B.A. - Master of Business Administration
 L.L.B. - Bachelor of Law (3 Years)
 B.Com. L.L.B. (Hons) (5 Years)
 B.A. L.L.B. (Hons) (5 Years)
 B.B.A. L.L.B. (Hons) (5 Years)
 L.L.M. - Intellectual Property Laws
 L.L.M. - Constitutional Law and Legal Order
 L.L.M. - Criminal Law
 B.A. - English*
 B.S.W. - Bachelor of Social Work
 B.Sc. - Physics*
 B.Sc. - Chemistry*
 B.Sc. - Mathematics*
 B.Sc. - Computer Science
 B.Sc. - Computer Science with Specialization in AI 
 B.Sc. - Visual Communication
 B.Sc. - Psychology
 B.Sc. - Fashion Design
 B.Sc. - Data Science
 B.Sc. - Information Technology
 B.Sc. - Biotechnology*
 B.Sc. - Microbiology
 B.Sc. - Biochemistry
 B.Sc. - Bioinformatics and Data Science
 B.Sc. - Forensic Sciences
 BCA - Bachelor of Computer Applications
 M.A. - English
 M.S.W. - Master of Social Work
 M.Sc. - Physics
 M.Sc. - Chemistry
 M.Sc. - Mathematics
 M.Sc. - Computer Science
 M.Sc. - Visual Communication
 M.Sc. - Bioinformatics and Data Science
 M.Sc. - Medical Biotechnology and Clinical  
                    Research
 M.Sc. - Computer Science (Integrated Course)
 M.Sc. - Software Engineering
 M.Sc. - Psychology
 M.C.A. - Master of Computer Applications
 B.D.S. - Bachelor of Dental Surgery
 M.D.S. - Paedodontics and Preventive Dentistry
 M.D.S. - Conservative Dentistry and Endodontics
 M.D.S. - Orthodontics and Dentofacial Orthopedics
 B.Pharm - Bachelor of Pharmacy (4 Years)
 D.Pharm - Diploma in Pharmacy (2 Years)
 Pharm.D - Doctor of Pharmacy (6 Years)
 M.Pharm - Pharmaceutics (2 Years)
 B.Sc. Nursing (4 Years)
 School of Physiotherapy
 B.Sc. - Clinical Nutrition and Dietetics
 B.Sc. - Medical Lab Technology
 B.Sc. - Radiology
 B.P.T - Bachelor of Physiotherapy (4.5 Years)
 Ph.D. - Doctor of Philosophy

 To contact the dean 
Computing -  Dr.L Lakshmanan - dean.computing@sathyabama.ac.in
 Electrical & Electronics - Dr. N. M. Nandhitha - dean.electronics@sathyabama.ac.in
 Mechanical - Dr. S. Ganesan - dean.mechanical@sathyabama.ac.in
 Bio & Chemical - Dr. V. Ramesh Kumar - dean.biochemical@sathyabama.ac.in
 Building & Environment - Dr. Devyani Gangopadhyay - dean.buildingenvironment@sathyabama.ac.in
 Science & Humanities - Dr. Rekha Chakravarthi - dean.artsandsciences@sathyabama.ac.in
 Management Studies - Dr. Uzma Tanveer Momin - dean.managementstudies@sathyabama.ac.in
 Law - Dr.Dilshad Shaik - deanlaw@sathyabama.ac.in
 Dental Sciences - Dr. K. M. Shahul Hameed Faizee - dean.dental@sathyabama.ac.in
 Pharmacy - Dr. P. Shanmuga Pandian - dean.pharmacy@sathyabama.ac.in
 Nursing - Dr.L.Lakshmi - dean.nursing@sathyabama.ac.in

 Class Timings: 9.00 A.M. to 3.15 P.M. for all UG and PG programmes

 Attendance will be taken for every class hour and the semester attendance
 percentage is calculated automatically from the class attendance
 Students should maintain 80% attendance for all theory courses and 100%
 attendance for all laboratory courses in a semester to appear for the End
 Semester Examinations
 Attendance is compulsory for both the Continuous Assessment
 Examinations
 Leave may be availed for genuine reasons with prior permission from
 mentor
 Half day leave or permission is not permitted, however, in the case of
 emergencies, if the parent accompanies the student to leave the campus
 on a genuine health related problems, students shall be allowed to leave. In
 the case of any other unfortunate incidents such as loss of blood relation,
 such request will be considered upon the verification from the parent over
 phone
 Permission will be given for the student to enter the campus one hour
 before the commencement of the afternoon session End Semester
 Examinations
 On duty may be availed for attending seminars, workshops, symposium, etc.
 after getting the approval from the Head of the Department 
On duty will be considered only after submitting the certificate/proof for
 attendance
 Maximum of 6 days per semester may be availed as ON DUTY
 Attendance report will be sent to parents via SMS 

 Each student will be provided with an Identity Card with his / her photo
 and name on it
 It is mandatory to wear the ID card inside the Campus and also while
 representing our institution in other College / University events such as
 sports, cultural and other academic activities
 Day scholars are not allowed to get into the bus for a destination other
 than mentioned as the boarding point in the ID Card and also not
 permitted to enter the hostel premises
 In case of loss or damage of ID card, duplicate identity card may be issued
 on submitting an application  and payment of ₹ 500 in the Student Help
 Desk

 Each student is allotted with a faculty adviser called as mentor for
 academic & non-academic guidance after enrolment
 In case of any queries/ issues, student shall contact his / her mentor

 Student ambassador (topper of the class) representing the voice of
 students from each class
 The views of the fellow classmates are raised by the student
 ambassadors in the meeting, which will be conducted once in a
 semester

  Students who carry 100 % attendance during their period of study will
 be awarded
 Best outgoing student with exemplary academic and overall
 performance will be appreciated and rewarded

 For genuine reasons, student shall apply for Re-examination of
 Continuous Assessment Examinations to the Director Administration
 through Head of the Department in case they couldn't write the
 examination on the scheduled date

  In case the student is not satisfied with the end semester result, they
 can apply for revaluation within the stipulated time mentioned in the
 website after the revaluation results announcement

 Value Added Courses are conducted by every school / department to
 make the notable addition to the students academic learning
 These courses also enable about current industry challenges
 Students develop skills through a diverse range of courses

 Curriculum is designed to facilitate Choice Based Credit System
 (CBCS). In this regard, course and faculty selection shall be done by a
 student within the mentioned dates announced in the LMS/ERP before
 semester begins. Students have to select the choices  with utmost care
 and the selected choices cannot be modified

 Students shall login to ERP, https://erp.sathyabama.ac.in/ to access their
 details after enrollment through their register number
 In case of any login issue student shall communicate to
 erpsupport@sathyabama.ac.in
 Student shall contact their mentor (class counsellor) for any data update 

  Student shall login LMS, https://sathyabama.cognibot.in/ to access the
 course syllabus, timetable, course materials, assignments, quizzes, etc.
 In case of any login issue student shall communicate to
 lmssupport@sathyabama.ac.in
 Student shall contact the respective course teacher for the course related
 issues

  The collection in the library encompasses 319184 books of 54039 titles
 varying in subjects like Engineering, Management, Architecture & Design,
 Law, Pharmacy, Physiotherapy , Nursing, Dental, Basic Science & Humanities
 and also includes reference books, 3179 CDs/DVDs and subscribed to 148
 print journals and 102 magazines in print and e-resources. Major e-resources
 such as IEEE Journals and Proceedings, Science Direct, ASME, ASCE, ACM
 Digital Library, Web of Science, Derwent Innovation Patent Database,
 ProQuest Central e-Journal package and ProQuest Academic Complete e
Book collection are accessible to the user community
 Students shall avail the facility (in campus) from  8 am to 8 pm on all working
 days
 Central Library is providing 24x7 services through Knimbus Remote Access
 and mLibrary mobile app
 Remote Access (Off Campus) to e-Resources of the Central Library
 url: https://sist.knimbus.com/ 
Student shall install mLibrary app from Google Play or App store to access
 our subscribed e-resources with federated search and also to access  
academic content including eLearning and multimedia.
 Username : student mail ID  
Password : user@knimbus

Student shall make use of the video lectures available in the official YouTube
 channel at  https://www.youtube.com/@sathyabamaofficial/videos

 Student shall access Wi-Fi facility inside the campus using the ERP
 credentials

 NCC   - Army wing, Sathyabama Institute of Science and Technology, belongs
 to 1 (TN) Medical Unit NCC
 NCC   -  Air wing, Sathyabama Institute of Science and Technology, belongs to
 1 (TN) Air Squadron NCC
 NCC   - Naval wing, Sathyabama Institute of Science and Technology, belongs
 to 4 (TN) Naval Technical Unit NCC
 Student shall contact ncc@sathyabama.ac.in or Associate NCC officers to join
 and participate in NCC activities
 Army wing  - Lieutenant P. Chandrasekar,
 Chandru.maths@sathyabama.ac.in

  NSS students undertake various on and off campus activities during weekends
 / after class timings
 The interested students shall contact Dr. M. John Paul, NSS coordinator to  
enroll themselves in NSS activities at nss@sathyabama.ac.in

Young volunteers can make a significant contribution to meet the needs of the
 most vulnerable people within their local communities through Red Cross youth
 programme
 Students shall contact Dr. M. John Paul, YRC Coordinator at
 yrc@sathyabama.ac.in to participate in the YRC activities

 The main objective of the Student Development Cell is to identify the potential
 of the student and to facilitate them in achieving their academic goals through
 various clubs
 Each club is headed by a club president (student) and a club coordinator
 (faculty) which holds a significant part of every student life in the campus
 The club plan events and activities throughout the year and is open to all
 students
 These clubs enrich the social, cultural and academic experience of students
 SDC provides an exclusive platform for different dimensions of learning,
 networking and socializing outside of the classroom
 SDC organizes a variety of events such as workshops, skill development
 programme, seminars and peer-to-peer learning sessions

  The Student Council is a dynamic representative body where the students
 involve themselves in the Institutional activities
 This facilitates the sharing of information between administrative officials
 and the students and serves as a communication bridge
 This comprises a President, Vice President, Secretary, Joint Secretary,
 Sports Secretary, Cultural Secretary, one student representative from each
 School, and a senior faculty member
 The Student Council meets twice a year to discuss various student-related
 issues and suggestions
 Student Council is highly supported by the Institution and recognized as the
 top student representative body
 Students are properly guided and mentored by the faculty to act
 responsibly for the mutual benefit of students and the Institution

 Student Help Desk acts as the primary level of support for the students and
 function in the campus
 All Bonafide certificates, fee receipts, arranging medical assistance for
 needy students, and any other student related issues are taken care at the
 Student Help Desk
 If there is any change of address or change in the mobile number of the
 parent, student is advised to approach “Student Help Desk” for the
 necessary update in the data
 Student shall contact the help desk at  studenthelpdesk@sathyabama.ac.in

  Placement Cell acts as a bridge for our students and recruiters
 This cell monitors the employment opportunities in various domains and
 invites the recruiters for campus recruitment of final year students
 Placement training is offered to students at different stages of their
 academics
 Industrial training requirements are identified, training programs are
 designed and facilitated to students effectively
 The training modules are regularly upgraded based on the current industry
 expectations and interactions with the recruiters
 Student shall contact Dr. E. John Bruce, Director (Placement & Corporate
 Affairs) at placements@sathyabama.ac.in or placement office for further
 details

 Students are not allowed to use the mobile phone in classrooms,
 laboratories, library and auditoriums
 Students should support to maintain the campus as plastic free
 Smoking and usage of tobacco, alcohol, drug abuse is strictly prohibited 
Students should respect other students and staff
 Students are not recommended to wear Torn attire/ Sleeveless T-Shirts /
 Tops / T-Shirts with obscene words or language, Trousers with more
 pockets
 Students should wear ID card whenever they board the bus or in the
 Institution premises 
"""

model = OllamaLLM(model="llama3.2")
prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model

import traceback

@app.route("/chatbot", methods=["POST", "OPTIONS"])
def chatbot():
    if request.method == "OPTIONS":
        return jsonify({"message": "CORS preflight check passed."}), 200

    try:
        data = request.json  # Parse JSON from the request
        print("Received data:", data)  # Debug log

        question = data.get("question", "")
        context = data.get("context", "")
        print("Question:", question)  # Debug log

        result = chain.invoke({"user_info": user_info, "context": context, "question": question})
        print("Response:", result)
        context += f"\nUser: {question}\nAI: {result}"

        return jsonify({"answer": result})  # Ensure the response has the "answer" key
    except Exception as e:
        print("Error occurred:", str(e))  # Log the error for debugging
        print("Full traceback:")
        print(traceback.format_exc())  # This will print the full error traceback
        return jsonify({"error": "Internal server error"}), 500




if __name__ == "__main__":
    app.run(debug=True)
