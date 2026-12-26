import {useEffect, useState} from 'react';
import { AppHeader } from './components/AppHeader';
import { Instructions } from './components/Instructions';
import type { Instruction } from './components/Instructions';
import { TextVerification } from './components/TextVerification.tsx';
import { Results } from './components/Results';
import { Error } from './components/Error';
import { Unroll } from './components/Unroll';
import { Footer } from  './components/Footer'

import { predictAuthorship, ApiError } from './services/api';
import type { PredictionResponse } from './services/api';

import { MIN_CHAR_COUNT, MAX_CHAR_COUNT } from './services/config';

import instructionTemplates from './assets/data/instructions.json';

//fill the length limits into a text, so it always matches the enforced limits
function fillLimits(text: string): string {
  return text
    .replace('{min}', MIN_CHAR_COUNT.toLocaleString('en-US'))
    .replace('{max}', MAX_CHAR_COUNT.toLocaleString('en-US'));
}

const templates: Instruction[] = instructionTemplates;
const instructions = templates.map(function (template) {
  const instruction: Instruction = { title: template.title, short: template.short, lead: template.lead, ordered: template.ordered };
  if (template.text != null) {
    instruction.text = fillLimits(template.text);
  }
  if (template.items != null) {
    instruction.items = template.items.map(function (item) {
      return { key: item.key, text: fillLimits(item.text) };
    });
  }
  return instruction;
});

function App() {
  const [text1, setText1] = useState('');
  const [text2, setText2] = useState('');
  const [isAnalyzing, setIsAnalyzing] = useState(false);
    const [result, setResult] = useState<PredictionResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

    useEffect(() => {
      if (result !== null) {
        const el = document.getElementById("results-section");
        //the focus follows the result, the Verify button loses it while it is disabled
        if (el) {
          el.scrollIntoView({ behavior: "smooth", block: "start" });
          el.focus({ preventScroll: true });
        }
      }
    }, [result]);
  //a result belongs to the texts it was made from, so an edited text removes it
  useEffect(() => {
    setResult(null);
  }, [text1, text2]);

  const handleAnalyze = async () => {
    if (!text1.trim() || !text2.trim()) {
      return;
    }

    setIsAnalyzing(true);
    setResult(null);

    setError(null);
    try {
      const response = await predictAuthorship(text1, text2);
      setResult(response);
    } catch (err) {
      if (err instanceof ApiError) {
        setError(err.message);
      } else {
        setError('An unexpected error occurred. Please try again.');
      }
      console.error('Prediction error:', err);
    } finally {
      setIsAnalyzing(false);
    }
  };

  return (
    <div className="relative min-h-screen">
      {/*ambient background, fixed behind the whole page*/}
      <div className="fog-layer" aria-hidden="true">
        <div className="fog-haze fog-haze-a" />
        <div className="fog-grain" />
      </div>
      <AppHeader />
      {/*same side padding as the header, content centered and capped at 1152px*/}
      <main className="px-6 md:px-10 lg:px-16">
        <div className="mx-auto max-w-6xl">
          <TextVerification
            text1={text1}
            text2={text2}
            onText1Change={setText1}
            onText2Change={setText2}
            isAnalyzing={isAnalyzing}
            onAnalyze={handleAnalyze}
          />
          {error != null && (
            <Unroll>
              <Error error={error} />
            </Unroll>
          )}
          {result !== null && (
            <Unroll>
              <Results result={result} />
            </Unroll>
          )}
          <Instructions instructions={instructions} />
        </div>
      </main>
      <Footer />
    </div>
  );
}

export default App;