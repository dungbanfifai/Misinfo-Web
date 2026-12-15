const TEAM = [
  {
    name: 'Nguyen Khoa Nguyen',
    alias: 'compositeconsumer',
    studentId: '106392415',
    title: 'Group Lead',
    contributions: ['Front-end development', 'Dataset and data-collection support'],
  },
  {
    name: 'Bui Minh Quan',
    alias: 'ElectronicHeart',
    studentId: '106216214',
    title: 'Back-end Developer',
    contributions: ['LLM-RAG builder', 'Data collection'],
  },
  {
    name: 'Pham Tran Quoc Dung',
    alias: 'Just simply Dung',
    studentId: '106396488',
    title: 'Back-end Developer',
    contributions: ['Dataset and database builder', 'Model selection and AI training'],
  },
];

export default function AboutContact({ onOpenScanner, onOpenInsights }) {
  return (
    <main className="about-contact-page section-slide">
      <section className="about-hero">
        <div className="about-hero-copy">
          <p className="about-eyebrow">ABOUT THE EYES OF VERACITY</p>
          <h1>Helping people think critically about what they read.</h1>
          <p>
            We are a student team exploring how machine learning and language technology can
            support people when they encounter potentially misleading online claims.
          </p>
          <button className="primary about-primary" type="button" onClick={onOpenScanner}>
            Try the Veracity Scanner
          </button>
        </div>
        <figure className="about-team-photo">
          <img src="/About.png" alt="The Eyes of Veracity student project team" />
          <figcaption>The team behind The Eyes of Veracity</figcaption>
        </figure>
      </section>

      <section className="about-section">
        <div className="about-section-heading">
          <p className="about-eyebrow">OUR PROJECT</p>
          <h2>A learning tool, not a truth machine</h2>
          <p>
            The website brings together a misinformation classifier and an assistant that can
            explain its assessment. The model looks for patterns learned from labeled datasets;
            it does not independently verify claims or search live sources.
          </p>
        </div>
        <div className="about-project-pillars">
          <article className="about-pillar">
            <span>01</span>
            <h3>Explore a claim</h3>
            <p>Submit text or a supported article link for a model-based assessment.</p>
          </article>
          <article className="about-pillar">
            <span>02</span>
            <h3>Understand the result</h3>
            <p>Review confidence, model context, and an explanation of what the result means.</p>
          </article>
          <article className="about-pillar">
            <span>03</span>
            <h3>Keep a critical eye</h3>
            <p>Use the output as a starting point for further checking, never as proof by itself.</p>
          </article>
        </div>
      </section>

      <section className="about-section">
        <div className="about-section-heading">
          <p className="about-eyebrow">THE PEOPLE</p>
          <h2>Meet our team</h2>
          <p>Each member contributes across the research, data, and engineering behind the project.</p>
        </div>
        <div className="about-team-grid">
          {TEAM.map((member, index) => (
            <article className="about-member-card" key={member.studentId}>
              <span className="about-member-number">TEAM MEMBER 0{index + 1}</span>
              <h3>{member.name}</h3>
              <p className="about-member-alias">Known as <strong>{member.alias}</strong></p>
              <p className="about-member-title">{member.title}</p>
              <ul>
                {member.contributions.map((contribution) => (
                  <li key={contribution}>{contribution}</li>
                ))}
              </ul>
              <p className="about-student-id">Student ID <span>{member.studentId}</span></p>
            </article>
          ))}
        </div>
      </section>

      <section className="about-section about-ambition">
        <div className="about-section-heading">
          <p className="about-eyebrow">LOOKING AHEAD</p>
          <h2>Our ambition for what comes next</h2>
          <p>
            We want to grow this prototype into a more useful, transparent, and dependable
            resource for people navigating online information.
          </p>
        </div>
        <div className="about-ambition-list">
          <p><strong>Broader, fresher coverage</strong><span>Build more representative datasets and evaluate how well the system handles new topics.</span></p>
          <p><strong>Evidence-aware explanations</strong><span>Explore ways to connect assessments with traceable sources while making uncertainty clear.</span></p>
          <p><strong>A more accessible product</strong><span>Improve the mobile experience, usability, and reliability as the website develops.</span></p>
          <p><strong>Anime girl AI assistant</strong><span>Explore a friendly anime-inspired assistant that makes fact-checking more approachable while keeping its explanations transparent.</span></p>
        </div>
      </section>

      <section className="about-contact-card">
        <div>
          <p className="about-eyebrow">CONTACT</p>
          <h2>Get in touch about the project</h2>
          <p>
            We have not published a team email or contact form yet. For course or project enquiries,
            please use the official communication channels provided by your course.
          </p>
        </div>
        <button className="about-secondary" type="button" onClick={onOpenInsights}>
          Explore Data Insights
        </button>
      </section>
    </main>
  );
}
