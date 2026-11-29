import {useEffect, useState} from 'react';
import { AppHeader } from './components/AppHeader';
import { Instructions } from './components/Instructions';
import { TextVerification } from './components/TextVerification.tsx';
import { Results } from './components/Results';
import { Error } from './components/Error';
import { Footer } from  './components/Footer'

import { predictAuthorship, ApiError } from './services/api';
import type { PredictionResponse } from './services/api';

import { MIN_CHAR_COUNT, MAX_CHAR_COUNT } from './services/config';

import instructionTemplates from './assets/data/instructions.json';

//fill the length limits into the texts, so they always match the enforced limits
const instructions = instructionTemplates.map(function (instruction) {
  const content = instruction.content
    .replace('{min}', MIN_CHAR_COUNT.toLocaleString('en-US'))
    .replace('{max}', MAX_CHAR_COUNT.toLocaleString('en-US'));
  return { title: instruction.title, content: content };
});

function App() {
  const [text1, setText1] = useState('');
  const [text2, setText2] = useState('');
  const [isAnalyzing, setIsAnalyzing] = useState(false);
    const [result, setResult] = useState<PredictionResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  //returns an empty field expandedInstructions, and function setExpandedInstructions to replace expandedInstructions
  const [expandedInstructions, setExpandedInstructions] = useState<number[]>([]);

  //function to open or close instruction based on its current state
  function toggleInstruction(index: number) {
      setExpandedInstructions(function (prev) {

      if (prev.includes(index)) {
        //returns a new list without the item
        return prev.filter(function (item) {
          return item !== index;
        });
      }
      //if instruction not in instructions, add it
      const copy = prev.slice();
      copy.push(index);
      return copy;
    });
  }

    useEffect(() => {
      if (result !== null) {
        const el = document.getElementById("results-section");
        if (el) el.scrollIntoView({ behavior: "smooth", block: "start" });
      }
    }, [result]);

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
          {error != null && <Error error={error} />}
          {result !== null && <Results result={result} />}
          <Instructions
            instructions={instructions}
            expandedInstructions={expandedInstructions}
            onToggle={toggleInstruction}
          />
        </div>
      </main>
      <Footer />
    </div>
  );
}

export default App;