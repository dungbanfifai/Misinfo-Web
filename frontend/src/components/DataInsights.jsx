import { Bar } from 'react-chartjs-2';
import './ChartSetup.js';

const DATASETS = [
  {
    key: 'liar',
    name: 'LIAR',
    type: 'Political claims',
    examples: 10163,
    train: 7114,
    validation: 1524,
    test: 1525,
    misleading: 55.5,
    medianWords: 16,
    macroF1: 62.76,
  },
  {
    key: 'welfake',
    name: 'WELFake',
    type: 'Full news articles',
    examples: 20000,
    train: 14000,
    validation: 2999,
    test: 3001,
    misleading: 45.5,
    medianWords: 405,
    macroF1: 97.71,
  },
  {
    key: 'covid',
    name: 'COVID-19',
    type: 'Social-media posts',
    examples: 10280,
    train: 7195,
    validation: 1542,
    test: 1543,
    misleading: 46.7,
    medianWords: 24,
    macroF1: 95.17,
  },
  {
    key: 'fakenewsnet',
    name: 'FakeNewsNet',
    type: 'News headlines',
    examples: 10348,
    train: 7243,
    validation: 1552,
    test: 1553,
    misleading: 49.4,
    medianWords: 11,
    macroF1: 77.06,
  },
];

const TOTAL_EXAMPLES = DATASETS.reduce((total, dataset) => total + dataset.examples, 0);
const TOTAL_TRAIN = DATASETS.reduce((total, dataset) => total + dataset.train, 0);
const TOTAL_TEST = DATASETS.reduce((total, dataset) => total + dataset.test, 0);
const AVERAGE_MACRO_F1 = DATASETS.reduce((total, dataset) => total + dataset.macroF1, 0) / DATASETS.length;

function getChartColors() {
  const styles = getComputedStyle(document.documentElement);
  return {
    text: styles.getPropertyValue('--dashboard-text').trim() || '#202127',
    muted: styles.getPropertyValue('--dashboard-muted').trim() || '#727681',
    border: styles.getPropertyValue('--dashboard-border').trim() || '#dedfe3',
    accent: styles.getPropertyValue('--dashboard-accent-strong').trim() || '#bf1c25',
  };
}

export default function DataInsights({ onOpenScanner }) {
  const colors = getChartColors();
  const sourceChart = {
    labels: DATASETS.map((dataset) => dataset.name),
    datasets: [
      {
        label: 'Reliable',
        data: DATASETS.map((dataset) => Number((100 - dataset.misleading).toFixed(1))),
        backgroundColor: '#43845f',
        borderRadius: 4,
        borderSkipped: false,
      },
      {
        label: 'Misleading',
        data: DATASETS.map((dataset) => dataset.misleading),
        backgroundColor: colors.accent,
        borderRadius: 4,
        borderSkipped: false,
      },
    ],
  };
  const sourceOptions = {
    indexAxis: 'y',
    responsive: true,
    maintainAspectRatio: false,
    scales: {
      x: {
        stacked: true,
        min: 0,
        max: 100,
        ticks: { color: colors.muted, callback: (value) => `${value}%` },
        grid: { color: colors.border },
        title: { display: true, text: 'Share of examples', color: colors.muted },
      },
      y: { stacked: true, ticks: { color: colors.text }, grid: { display: false } },
    },
    plugins: {
      legend: { position: 'bottom', labels: { color: colors.text, usePointStyle: true, pointStyle: 'rectRounded' } },
      tooltip: { callbacks: { label: (item) => ` ${item.dataset.label}: ${item.raw}%` } },
    },
  };
  const performanceChart = {
    labels: DATASETS.map((dataset) => dataset.name),
    datasets: [{
      label: 'Macro-F1',
      data: DATASETS.map((dataset) => dataset.macroF1),
      backgroundColor: colors.accent,
      borderRadius: 5,
      borderSkipped: false,
      barThickness: 22,
    }],
  };
  const performanceOptions = {
    indexAxis: 'y',
    responsive: true,
    maintainAspectRatio: false,
    scales: {
      x: {
        min: 0,
        max: 100,
        ticks: { color: colors.muted, callback: (value) => `${value}%` },
        grid: { color: colors.border },
        title: { display: true, text: 'Macro-F1 on held-out test split (%)', color: colors.muted },
      },
      y: { ticks: { color: colors.text }, grid: { display: false } },
    },
    plugins: {
      legend: { display: false },
      tooltip: { callbacks: { label: (item) => ` Macro-F1: ${item.raw}%` } },
    },
  };

  return (
    <main className="data-insights-page section-slide">
      <header className="insights-hero">
        <div>
          <p className="insights-eyebrow">THE DATA BEHIND THE DETECTOR</p>
          <h1>Data Insights</h1>
          <p className="insights-intro">
            Explore the four public datasets used to train and evaluate the misinformation classifier.
            These benchmarks describe model performance on held-out examples, not the truth of an individual claim.
          </p>
        </div>
        <button className="primary insights-cta" type="button" onClick={onOpenScanner}>
          Open Veracity Scanner
        </button>
      </header>

      <section className="insights-kpis" aria-label="Dataset and model summary">
        <article className="insights-kpi">
          <span>Benchmark examples</span>
          <strong>{TOTAL_EXAMPLES.toLocaleString()}</strong>
          <small>Across four datasets</small>
        </article>
        <article className="insights-kpi">
          <span>Training examples</span>
          <strong>{TOTAL_TRAIN.toLocaleString()}</strong>
          <small>Used to fit the models</small>
        </article>
        <article className="insights-kpi">
          <span>Held-out test examples</span>
          <strong>{TOTAL_TEST.toLocaleString()}</strong>
          <small>Reserved for final evaluation</small>
        </article>
        <article className="insights-kpi insights-kpi-accent">
          <span>Average dataset macro-F1</span>
          <strong>{AVERAGE_MACRO_F1.toFixed(1)}%</strong>
          <small>Final routed ensemble</small>
        </article>
      </section>

      <section className="insights-chart-grid" aria-label="Dataset and model charts">
        <article className="insights-card">
          <div className="insights-card-heading">
            <div>
              <p className="insights-eyebrow">CLASS BALANCE</p>
              <h2>Reliable and misleading examples</h2>
            </div>
          </div>
          <p className="insights-card-copy">Each source has a different mix of labels in its processed benchmark.</p>
          <div className="insights-chart">
            <Bar data={sourceChart} options={sourceOptions} />
          </div>
        </article>
        <article className="insights-card">
          <div className="insights-card-heading">
            <div>
              <p className="insights-eyebrow">HELD-OUT EVALUATION</p>
              <h2>Final ensemble macro-F1</h2>
            </div>
          </div>
          <p className="insights-card-copy">Scores are reported separately for each test dataset.</p>
          <div className="insights-chart">
            <Bar data={performanceChart} options={performanceOptions} />
          </div>
        </article>
      </section>

      <section className="insights-card insights-dataset-card">
        <div className="insights-card-heading">
          <div>
            <p className="insights-eyebrow">DATASET BREAKDOWN</p>
            <h2>Different sources, different text</h2>
          </div>
        </div>
        <div className="insights-table-wrap">
          <table className="insights-table">
            <thead>
              <tr>
                <th scope="col">Dataset</th>
                <th scope="col">Content type</th>
                <th scope="col">Examples</th>
                <th scope="col">Train / validation / test</th>
                <th scope="col">Median words</th>
              </tr>
            </thead>
            <tbody>
              {DATASETS.map((dataset) => (
                <tr key={dataset.key}>
                  <th scope="row">{dataset.name}</th>
                  <td>{dataset.type}</td>
                  <td>{dataset.examples.toLocaleString()}</td>
                  <td>{dataset.train.toLocaleString()} / {dataset.validation.toLocaleString()} / {dataset.test.toLocaleString()}</td>
                  <td>{dataset.medianWords}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <aside className="insights-note">
        <span className="insights-note-mark" aria-hidden="true">i</span>
        <div>
          <h2>How to read these results</h2>
          <p>
            Data was split into training, validation, and test sets. The test set is held out from model selection.
            The datasets are English-language and mostly cover material from 2007–2021; publisher and topic patterns
            can influence scores. This classifier learns patterns in its training data and does not independently
            verify claims or consult live sources.
          </p>
        </div>
      </aside>
    </main>
  );
}
