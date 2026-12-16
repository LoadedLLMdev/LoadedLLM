import { Layers3 } from 'lucide-react';
import type { CSSProperties } from 'react';
import type { Model } from './types';

const assets = import.meta.glob<string>('./assets/logos/*.webp', { query: '?url', import: 'default', eager: true });

const families = [
  ['thinkingmachines', /\b(?:thinking[- ]?machines|inkling)/i],
  ['bonsai', /\b(?:bonsai|prism[- ]?ml)\b/i],
  ['liquid', /\b(?:lfm\d*[a-z]*|liquid[- ]?ai|liquid)\b/i],
  ['deepseek', /\bdeep[- ]?seek/i],
  ['qwen', /\b(?:qwen|qwq|alibaba|tongyi)/i],
  ['gemma', /\b(?:med)?gemma/i],
  ['gemini', /\bgemini/i],
  ['meta', /\b(?:llama|meta(?:[- ]?ai)?)(?:\b|\d)/i],
  ['mistral', /\b(?:mistral|mixtral|magistral|codestral|pixtral|devstral)/i],
  ['microsoft', /\b(?:phi[- ._]?\d|phi[234]|microsoft)/i],
  ['claude', /\b(?:claude|anthropic)/i],
  ['cohere', /\b(?:cohere|command[- _]?r)/i],
  ['kimi', /\b(?:kimi|moonshot)/i],
  ['hunyuan', /\b(?:hunyuan|tencent)/i],
  ['minimax', /\bminimax/i],
  ['chatglm', /\b(?:chatglm|glm[- _]?\d|zhipu)/i],
  ['nvidia', /\b(?:nvidia|nemotron)/i],
  ['stability', /\b(?:stability|stable[- ]diffusion|sdxl)/i],
  ['flux', /\b(?:flux|black[- ]forest[- ]labs)/i],
  ['openai', /\b(?:openai|gpt[- ]oss|whisper)/i],
  ['google', /\b(?:google|deepmind)/i],
  ['unsloth', /\bunsloth\b/i]
] as const;

export function ModelLogo({ model, className = '' }: { model: Pick<Model, 'creator' | 'title' | 'facts' | 'repo'>; className?: string }) {
  const identity = [model.creator, model.title, model.facts.family, model.repo?.id, model.facts.organization];
  const brand = identity.map(value => families.find(([, pattern]) => value && pattern.test(value))?.[0]).find(Boolean);
  const logo = brand && assets[`./assets/logos/${brand}.webp`];
  const tints: Partial<Record<NonNullable<typeof brand>, string>> = {
    liquid: 'linear-gradient(145deg, #a4e9ff, #48a9ee)',
    openai: 'linear-gradient(145deg, #b4f0cf, #51beae)',
    flux: 'linear-gradient(145deg, #c4b1fa, #838aff)',
    bonsai: 'linear-gradient(145deg, #ccfbbc, #50c9a8)'
  };
  const tint = brand && tints[brand];
  return <span className={`model-logo ${className}`} aria-hidden="true" data-brand={brand || undefined}>
    {logo && tint ? <span className="logo-tinted" style={{ '--logo': `url("${logo}")`, '--logo-color': tint } as CSSProperties}/>
      : logo ? <img src={logo} alt="" decoding="async" draggable={false}/>
      : <span className="logo-fallback"><Layers3 size="60%" strokeWidth={1.45}/></span>}
  </span>;
}
