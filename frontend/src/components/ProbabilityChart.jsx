import { Doughnut } from 'react-chartjs-2';
import './ChartSetup.js';
import { VERDICTS, VERDICT_ORDER } from '../theme.js';

// Doughnut: how the model's probability is split across verdict classes.
export default function ProbabilityChart({ probabilities, verdict, confidence }) {
  const shownVerdicts = VERDICT_ORDER.filter((key) => (probabilities[key] ?? 0) > 0);
  const data = {
    labels: shownVerdicts.map((k) => VERDICTS[k].label),
    datasets: [
      {
        data: shownVerdicts.map((k) => Math.round((probabilities[k] ?? 0) * 100)),
        backgroundColor: shownVerdicts.map((k) => VERDICTS[k].color),
        borderWidth: 2,
        borderColor: 'transparent',
      },
    ],
  };

  const options = {
    cutout: '68%',
    plugins: {
      legend: { position: 'bottom', labels: { boxWidth: 10, usePointStyle: true } },
      tooltip: { callbacks: { label: (c) => ` ${c.label}: ${c.raw}%` } },
    },
  };

  return (
    <figure className="chart-box" aria-label="Verdict probability breakdown">
      <figcaption>Estimated probability by class</figcaption>
      <div className="doughnut-wrap">
        <Doughnut data={data} options={options} />
        <div className="doughnut-center">
          <strong>{Math.round(confidence * 100)}%</strong>
          <span>{VERDICTS[verdict].label}</span>
        </div>
      </div>
    </figure>
  );
}
