import React from 'react';
import { createRoot } from 'react-dom/client';
import './styles.css'; // first, so Chart.js can read the CSS colour variables
import App from './App.jsx';

createRoot(document.getElementById('root')).render(<App />);
