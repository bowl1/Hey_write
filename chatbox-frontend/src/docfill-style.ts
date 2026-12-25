import styled, { css } from "styled-components";

const ink = "#1f2a30";
const muted = "#5f6b70";
const line = "#dcd8cf";
const paper = "#fffdf9";
const accent = "#b45a32";

export const tones = {
  verified: { color: "#21643f", background: "#e4f1e8" },
  analysis: { color: "#3f4f8a", background: "#e8ebf7" },
  unofficial: { color: "#7a5510", background: "#fbf0d6" },
  conflict: { color: "#9b2c22", background: "#fbe6e2" },
  unverified: { color: "#9b2c22", background: "#fbe6e2" },
  missing: { color: "#7a5510", background: "#fbf0d6" },
  not_applicable: { color: muted, background: "#efece5" },
  confirmed: { color: "#21643f", background: "#e4f1e8" },
  pending: { color: muted, background: "#efece5" },
};
export type Tone = keyof typeof tones;

const focus = css`
  &:focus-visible { outline: 3px solid ${accent}; outline-offset: 2px; }
`;

export const Page = styled.main`
  max-width: 1560px;
  margin: 0 auto;
  padding: 1.5rem clamp(1rem, 3vw, 2.5rem) 4rem;
  color: ${ink};
  line-height: 1.5;
`;

export const TopBar = styled.header`
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 1rem;
  margin-bottom: 2rem;
  strong { font-family: "Playfair Display", Georgia, serif; font-size: 1.5rem; }
  nav { display: flex; flex-wrap: wrap; justify-content: flex-end; gap: 0.5rem 1rem; align-items: center; }
  nav span { color: ${muted}; overflow-wrap: anywhere; }
  a { color: ${muted}; ${focus} }
`;

export const Intro = styled.div`
  max-width: 46rem;
  margin-bottom: 2rem;
  h1 {
    font-family: "Playfair Display", Georgia, serif;
    font-size: clamp(1.9rem, 4vw, 2.75rem);
    line-height: 1.15;
    margin: 0 0 0.75rem;
    text-wrap: balance;
  }
  p { margin: 0; color: ${muted}; font-size: 1.05rem; }
`;

export const Button = styled.button<{ $primary?: boolean }>`
  font: inherit;
  font-weight: 600;
  padding: 0.6rem 1.1rem;
  border-radius: 6px;
  border: 1px solid ${({ $primary }) => ($primary ? accent : "#b9b2a4")};
  background: ${({ $primary }) => ($primary ? accent : paper)};
  color: ${({ $primary }) => ($primary ? "#fff" : ink)};
  cursor: pointer;
  &:hover:not(:disabled) { filter: brightness(0.95); }
  &:disabled { opacity: 0.5; cursor: not-allowed; }
  ${focus}
`;

export const StartGrid = styled.div`
  display: grid;
  grid-template-columns: minmax(0, 1.25fr) minmax(0, 1fr);
  gap: 2.5rem;
  h2 { font-size: 1.1rem; margin: 0 0 1rem; }
  @media (max-width: 860px) { grid-template-columns: 1fr; }
`;

export const UploadForm = styled.form`
  align-self: start;
  background: ${paper};
  border: 1px solid ${line};
  border-radius: 10px;
  padding: 1.5rem;
  fieldset { border: 0; padding: 0; margin: 0 0 1.5rem; min-width: 0; }
  label { display: block; font-weight: 600; margin-bottom: 0.25rem; }
  small { display: block; color: ${muted}; font-size: 0.9rem; margin-bottom: 0.6rem; }
  input[type="file"] { max-width: 100%; font: inherit; font-size: 0.95rem; ${focus} }
  ul { list-style: none; margin: 0.75rem 0 0; padding: 0; }
  li {
    display: flex; justify-content: space-between; gap: 1rem; padding: 0.35rem 0;
    border-top: 1px solid ${line}; overflow-wrap: anywhere;
  }
  li button { border: 0; background: none; color: ${accent}; font: inherit; cursor: pointer; ${focus} }
`;

export const Example = styled.article`
  padding: 0 0 1.5rem;
  margin-bottom: 1.5rem;
  border-bottom: 1px solid ${line};
  &:last-child { border-bottom: 0; }
  h3 { margin: 0 0 0.25rem; font-size: 1.1rem; }
  p { margin: 0 0 0.75rem; color: ${muted}; }
  ul { margin: 0 0 1rem; padding-left: 1.1rem; font-size: 0.9rem; }
  li button {
    padding: 0.15rem 0; border: 0; background: none; color: ${ink}; font: inherit; text-align: left;
    text-decoration: underline; cursor: pointer; overflow-wrap: anywhere; ${focus}
  }
`;

export const PreviewDialog = styled.dialog`
  width: min(60rem, calc(100vw - 2rem));
  height: min(54rem, calc(100vh - 2rem));
  max-width: none;
  max-height: none;
  padding: 0;
  border: 1px solid ${line};
  border-radius: 10px;
  background: #fff;
  color: ${ink};
  overflow: hidden;
  &[open] { display: flex; flex-direction: column; }
  &::backdrop { background: rgb(31 42 48 / 55%); }
  > header { display: flex; align-items: center; gap: 1rem; padding: 0.75rem 1rem; border-bottom: 1px solid ${line}; }
  h2 { flex: 1; min-width: 0; margin: 0; font-size: 1.05rem; overflow-wrap: anywhere; }
  a { color: ${accent}; ${focus} }
  iframe { flex: 1; width: 100%; border: 0; }
  img { display: block; max-width: 100%; margin: 0 auto; }
  > div { flex: 1; overflow: auto; padding: 1.25rem; line-height: 1.55; ${focus} }
  p { margin: 0 0 0.75rem; white-space: pre-wrap; overflow-wrap: anywhere; }
  table { border-collapse: collapse; margin-bottom: 1rem; font-size: 0.92rem; }
  td { min-width: 5rem; height: 2.1rem; padding: 0.4rem 0.6rem; border: 1px solid ${line}; vertical-align: top; white-space: pre-wrap; }
`;

export const Alert = styled.p`
  background: ${tones.conflict.background};
  color: ${tones.conflict.color};
  padding: 0.75rem 1rem;
  border-radius: 6px;
  margin: 0 0 1.5rem;
`;

export const ResultHead = styled.div`
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: flex-end;
  gap: 1rem 2rem;
  margin-bottom: 1.25rem;
  h1 { font-family: "Playfair Display", Georgia, serif; font-size: 1.7rem; margin: 0 0 0.35rem; overflow-wrap: anywhere; }
  p { margin: 0; color: ${muted}; }
`;

export const ExportBox = styled.div`
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.75rem 1rem;
  label { display: flex; align-items: center; gap: 0.5rem; }
  input { width: 1.1rem; height: 1.1rem; accent-color: ${accent}; ${focus} }
`;

export const Workspace = styled.div`
  display: grid;
  grid-template-columns: minmax(0, 1fr) 390px;
  gap: 1.5rem;
  align-items: start;
  @media (max-width: 1100px) { grid-template-columns: minmax(0, 1fr); }
`;

export const Sheet = styled.section`
  background: ${paper};
  border: 1px solid ${line};
  border-radius: 10px;
  margin-bottom: 1.25rem;
  overflow-x: auto;
  dl { display: grid; grid-template-columns: minmax(8rem, 14rem) minmax(0, 1fr); margin: 0; }
  dt { padding: 0.85rem 1rem; font-weight: 600; border-bottom: 1px solid ${line}; }
  dd { margin: 0; border-bottom: 1px solid ${line}; }
  dt:last-of-type, dd:last-of-type { border-bottom: 0; }
  table { border-collapse: collapse; width: 100%; font-size: 0.92rem; }
  thead th { text-align: left; background: #2f4858; color: #fff; padding: 0.7rem 0.75rem; font-weight: 600; }
  tbody th { text-align: left; vertical-align: top; padding: 0.75rem; min-width: 8.5rem; max-width: 11rem; }
  td { padding: 0; vertical-align: top; min-width: 6.5rem; height: 1px; }
  tbody tr + tr > * { border-top: 1px solid ${line}; }
  tbody tr > * + * { border-left: 1px solid ${line}; }
`;

export const Cell = styled.button<{ $selected: boolean }>`
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  gap: 0.4rem;
  width: 100%;
  height: 100%;
  min-height: 3rem;
  padding: 0.7rem 0.75rem;
  border: 0;
  text-align: left;
  font: inherit;
  color: inherit;
  cursor: pointer;
  overflow-wrap: anywhere;
  background: ${({ $selected }) => ($selected ? "#f6e9e0" : "transparent")};
  &:hover:not(:disabled) { background: ${({ $selected }) => ($selected ? "#f6e9e0" : "#f7f3ea")}; }
  &:disabled { cursor: default; }
  &:focus-visible { outline: 3px solid ${accent}; outline-offset: -3px; }
`;

export const Badge = styled.span<{ $tone: Tone }>`
  display: inline-block;
  font-size: 0.78rem;
  font-weight: 600;
  padding: 0.1rem 0.5rem;
  border-radius: 4px;
  white-space: nowrap;
  color: ${({ $tone }) => tones[$tone].color};
  background: ${({ $tone }) => tones[$tone].background};
`;

export const Evidence = styled.aside`
  position: sticky;
  top: 1rem;
  max-height: calc(100vh - 2rem);
  overflow-y: auto;
  background: ${paper};
  border: 1px solid ${line};
  border-radius: 10px;
  padding: 1.25rem;
  ${focus}
  h2 { font-size: 1.1rem; margin: 0 0 0.5rem; }
  h3 { font-size: 0.95rem; margin: 1.25rem 0 0.5rem; }
  p { margin: 0 0 0.75rem; overflow-wrap: anywhere; }
  label { display: block; font-weight: 600; font-size: 0.95rem; margin: 1.25rem 0 0.35rem; }
  textarea {
    width: 100%; min-height: 4.5rem; font: inherit; padding: 0.6rem; border: 1px solid #b9b2a4;
    border-radius: 6px; background: #fff; margin-bottom: 0.6rem; ${focus}
  }
  @media (max-width: 1100px) { position: static; max-height: none; }
`;

export const Source = styled.figure`
  margin: 0 0 1rem;
  padding: 0.85rem 1rem;
  border: 1px solid ${line};
  border-radius: 6px;
  background: #fff;
  figcaption { font-size: 0.88rem; margin-bottom: 0.5rem; overflow-wrap: anywhere; }
  figcaption strong { display: block; }
  figcaption span { color: ${muted}; }
  blockquote { margin: 0; font-size: 0.95rem; overflow-wrap: anywhere; }
  p { margin: 0.35rem 0 0; color: ${muted}; font-size: 0.85rem; }
  mark { background: #ffe58a; color: inherit; padding: 0.05em 0; }
  a { color: ${accent}; font-size: 0.9rem; ${focus} }
`;

export const LawBox = styled.section`
  margin-bottom: 1.25rem;
  padding: 1rem 1.15rem;
  border: 1px solid ${line};
  border-radius: 6px;
  background: #fff;
  h2 { margin: 0 0 0.5rem; font-size: 1.05rem; }
  ul { margin: 0; padding: 0; list-style: none; }
  li { margin-bottom: 0.75rem; overflow-wrap: anywhere; }
  p { margin: 0.25rem 0; }
  a { color: ${accent}; ${focus} }
  summary { cursor: pointer; margin-bottom: 0.5rem; color: ${muted}; ${focus} }
  small { color: ${muted}; }
`;

export const PhotoCrop = styled.a`
  position: relative;
  display: block;
  overflow: hidden;
  margin-bottom: 0.6rem;
  border-radius: 4px;
  ${focus}
  img { position: absolute; left: 0; width: 100%; }
  svg { position: absolute; inset: 0; width: 100%; height: 100%; }
  polygon { fill: rgb(255 213 74 / 22%); stroke: #e0a100; stroke-width: 5; stroke-linejoin: round; }
`;

export const Activity = styled.details`
  margin-bottom: 1.25rem;
  color: ${muted};
  summary { cursor: pointer; ${focus} }
  ol { margin: 0.5rem 0 0; padding-left: 1.25rem; max-height: 14rem; overflow-y: auto; font-size: 0.9rem; }
`;

export const SignInDialog = styled.dialog`
  width: calc(100% - 2rem);
  max-width: 420px;
  padding: 1.75rem;
  border: 1px solid ${line};
  border-radius: 8px;
  background: ${paper};
  color: ${ink};
  line-height: 1.5;
  &::backdrop { background: rgb(31 42 48 / 45%); }
  h2 { margin: 0 0 0.35rem; font-size: 1.3rem; }
  p { margin: 0 0 1rem; color: ${muted}; }
  label { display: block; margin: 0 0 0.3rem; font-weight: 600; }
  input {
    width: 100%; margin-bottom: 1rem; padding: 0.6rem; font: inherit; border: 1px solid #b9b2a4;
    border-radius: 6px; background: #fff; ${focus}
  }
  form ${Button} { width: 100%; }
  footer { display: flex; justify-content: space-between; gap: 0.75rem; margin-top: 1rem; }
`;

export const SavedList = styled.section`
  margin-bottom: 2.5rem;
  h2 { margin: 0 0 0.75rem; font-size: 1.1rem; }
  ul { margin: 0; padding: 0; list-style: none; border: 1px solid ${line}; border-radius: 6px; background: ${paper}; }
  li { display: flex; flex-wrap: wrap; align-items: center; gap: 0.5rem 1rem; padding: 0.7rem 1rem; }
  li + li { border-top: 1px solid ${line}; }
  li span { flex: 1 1 14rem; overflow-wrap: anywhere; }
  small { display: block; color: ${muted}; }
`;
