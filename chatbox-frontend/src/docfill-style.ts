import styled, { css, keyframes } from "styled-components";

const ink = "#16213a";
const muted = "#566178";
const line = "#d8dfea";
const paper = "#ffffff";
const wash = "#f2f5fa";
const link = "#2547d0";
/** The highlighter: the chosen answer and the words that prove it share this colour, and nothing else uses it. */
const marker = "#ffe45c";
const markerSoft = "#fff8d1";
const wide = "@media (max-width: 1100px)";

export const tones = {
  verified: { color: "#1c6b46", background: "transparent" },
  confirmed: { color: "#1c6b46", background: "transparent" },
  analysis: { color: "#514aa6", background: "transparent" },
  unofficial: { color: "#8a4b00", background: "#ffeedb" },
  conflict: { color: "#a9251d", background: "#fde7e5" },
  unverified: { color: "#a9251d", background: "#fde7e5" },
  missing: { color: "#8a4b00", background: "#ffeedb" },
  not_applicable: { color: muted, background: "transparent" },
  pending: { color: muted, background: "transparent" },
};
export type Tone = keyof typeof tones;

const focus = css`
  &:focus-visible { outline: 3px solid ${link}; outline-offset: 2px; }
`;
const card = css`
  background: ${paper};
  border: 1px solid ${line};
  border-radius: 12px;
`;
const pulse = keyframes`50% { opacity: 0.35; }`;

export const Page = styled.main`
  max-width: 1520px;
  margin: 0 auto;
  padding: 1.25rem clamp(1rem, 3vw, 2.5rem) 4rem;
  color: ${ink};
  line-height: 1.5;
  h1, h2, h3 { line-height: 1.25; letter-spacing: -0.01em; }
  mark { background: ${marker}; color: inherit; padding: 0.05em 0.1em; border-radius: 2px; }
`;

export const TopBar = styled.header`
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 1rem;
  margin-bottom: clamp(1.5rem, 3vw, 2.25rem);
  strong { font-size: 1.3rem; font-weight: 700; letter-spacing: -0.02em; }
  nav { display: flex; flex-wrap: wrap; justify-content: flex-end; gap: 0.5rem 0.75rem; align-items: center; }
  nav span { color: ${muted}; overflow-wrap: anywhere; }
`;

export const Intro = styled.div`
  display: grid;
  grid-template-columns: minmax(0, 1.25fr) minmax(0, 1fr);
  align-items: center;
  gap: 1.5rem 2.5rem;
  margin-bottom: 2.25rem;
  h1 {
    max-width: 17em;
    margin: 0 0 1rem;
    font-size: clamp(2rem, 3.6vw, 3rem);
    line-height: 1.12;
    letter-spacing: -0.03em;
    text-wrap: balance;
    isolation: isolate;
  }
  /* Behind the heading and short of the line above, so the colour never covers its letters. */
  h1 mark {
    position: relative;
    z-index: -1;
    background: linear-gradient(transparent 16%, ${marker} 16%, ${marker} 94%, transparent 94%);
    box-decoration-break: clone;
    -webkit-box-decoration-break: clone;
  }
  p { max-width: 38rem; margin: 0; color: ${muted}; font-size: 1.08rem; }
  @media (max-width: 860px) { grid-template-columns: minmax(0, 1fr); }
`;

export const Demo = styled.figure`
  ${card}
  margin: 0;
  overflow: hidden;
  > div { display: flex; align-items: center; justify-content: space-between; gap: 1rem; padding: 0.8rem 1rem; }
  > div > span:first-child { color: ${muted}; }
  b { padding: 0.15rem 0.5rem; border-radius: 4px; background: ${marker}; font-size: 1.1rem; }
  figcaption { padding: 0.65rem 1rem; color: ${muted}; font-size: 0.88rem; }
  > a { margin: 0; border-radius: 0; }
`;

export const Button = styled.button<{ $primary?: boolean; $quiet?: boolean }>`
  min-height: 2.6rem;
  padding: 0.5rem 1.05rem;
  border: 1px solid ${({ $primary, $quiet }) => ($primary ? ink : $quiet ? "transparent" : "#b4bfd1")};
  border-radius: 8px;
  background: ${({ $primary, $quiet }) => ($primary ? ink : $quiet ? "transparent" : paper)};
  color: ${({ $primary }) => ($primary ? "#fff" : ink)};
  font: inherit;
  font-weight: 600;
  cursor: pointer;
  transition: background-color 0.15s, border-color 0.15s;
  &:hover:not(:disabled) {
    background: ${({ $primary }) => ($primary ? "#2a3a60" : "#e8edf6")};
    border-color: ${({ $primary, $quiet }) => ($primary ? "#2a3a60" : $quiet ? "transparent" : "#8c9ab3")};
  }
  &:disabled { background: ${({ $quiet }) => ($quiet ? "transparent" : "#e4e9f2")}; border-color: transparent; color: #66718a; cursor: not-allowed; }
  ${focus}
`;

export const StartGrid = styled.div`
  display: grid;
  grid-template-columns: minmax(0, 1.25fr) minmax(0, 1fr);
  gap: 2.5rem;
  h2 { margin: 0 0 1rem; font-size: 1.25rem; }
  @media (max-width: 860px) { grid-template-columns: minmax(0, 1fr); }
`;

export const UploadForm = styled.form`
  ${card}
  align-self: start;
  padding: clamp(1.1rem, 2.5vw, 1.75rem);
  fieldset { min-width: 0; margin: 0 0 1.5rem; padding: 0; border: 0; }
  label { display: block; font-weight: 600; }
  small { display: block; color: ${muted}; font-size: 0.9rem; }
  fieldset > small { margin: 0.1rem 0 0.6rem; }
  ul { margin: 0.6rem 0 0; padding: 0; list-style: none; }
  li { display: flex; align-items: center; gap: 0.6rem; padding: 0.15rem 0; }
  li span { flex: 1; min-width: 0; overflow-wrap: anywhere; }
  svg { flex: none; color: ${muted}; }
  > ${Button} { width: 100%; min-height: 3rem; }
  > small { margin-top: 1rem; }
`;

/** The real file input covers the box, so clicking, dropping and the keyboard all work without extra code. */
export const DropBox = styled.div<{ $filled?: boolean }>`
  position: relative;
  display: flex;
  align-items: center;
  gap: 0.75rem;
  min-height: 4.25rem;
  padding: 0.75rem 1rem;
  border: 1.5px ${({ $filled }) => ($filled ? "solid" : "dashed")} #9dabc4;
  border-radius: 8px;
  background: ${({ $filled }) => ($filled ? paper : wash)};
  transition: background-color 0.15s, border-color 0.15s;
  span { min-width: 0; overflow-wrap: anywhere; }
  b { font-weight: 600; color: ${link}; }
  input { position: absolute; inset: 0; width: 100%; height: 100%; opacity: 0; cursor: pointer; font-size: 1rem; }
  &:hover { border-color: ${link}; background: #eaf0fd; }
  &:focus-within { outline: 3px solid ${link}; outline-offset: 2px; }
`;

export const Example = styled.article`
  ${card}
  padding: 1.25rem;
  margin-bottom: 1rem;
  h3 { margin: 0 0 0.3rem; font-size: 1.08rem; }
  p { margin: 0 0 0.85rem; color: ${muted}; }
  ul { display: flex; flex-wrap: wrap; gap: 0.4rem; margin: 0 0 1.1rem; padding: 0; list-style: none; font-size: 0.88rem; }
  li button {
    display: inline-flex; align-items: center; gap: 0.4rem; min-height: 2rem; padding: 0.2rem 0.6rem;
    border: 1px solid ${line}; border-radius: 6px; background: ${wash}; color: ${ink}; font: inherit;
    text-align: left; cursor: pointer; overflow-wrap: anywhere; ${focus}
  }
  li button:hover { border-color: ${link}; background: #eaf0fd; }
  li:first-child button { font-weight: 600; background: ${paper}; border-color: #9dabc4; }
  svg { flex: none; color: ${muted}; }
`;

export const PreviewDialog = styled.dialog`
  width: min(60rem, calc(100vw - 2rem));
  height: min(54rem, calc(100vh - 2rem));
  max-width: none;
  max-height: none;
  padding: 0;
  border: 0;
  border-radius: 12px;
  background: ${paper};
  color: ${ink};
  overflow: hidden;
  &[open] { display: flex; flex-direction: column; }
  &::backdrop { background: rgb(22 33 58 / 55%); }
  > header { display: flex; align-items: center; gap: 1rem; padding: 0.75rem 1rem; border-bottom: 1px solid ${line}; }
  h2 { flex: 1; min-width: 0; margin: 0; font-size: 1.05rem; overflow-wrap: anywhere; }
  a { color: ${link}; ${focus} }
  iframe { flex: 1; width: 100%; border: 0; }
  img { display: block; max-width: 100%; margin: 0 auto; }
  > div { flex: 1; overflow: auto; padding: 1.25rem; line-height: 1.55; ${focus} }
  p { margin: 0 0 0.75rem; white-space: pre-wrap; overflow-wrap: anywhere; }
  table { border-collapse: collapse; margin-bottom: 1rem; font-size: 0.92rem; }
  td { min-width: 5rem; height: 2.1rem; padding: 0.4rem 0.6rem; border: 1px solid ${line}; vertical-align: top; white-space: pre-wrap; }
`;

export const Alert = styled.p`
  margin: 0 0 1.5rem;
  padding: 0.75rem 1rem;
  border-radius: 8px;
  background: ${tones.conflict.background};
  color: ${tones.conflict.color};
`;

export const ResultHead = styled.div`
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: flex-end;
  gap: 1rem 2rem;
  margin-bottom: 1.1rem;
  h1 { margin: 0 0 0.3rem; font-size: clamp(1.5rem, 2.6vw, 2rem); letter-spacing: -0.02em; overflow-wrap: anywhere; }
  p { margin: 0; color: ${muted}; }
`;

export const ExportBox = styled.div`
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.6rem 0.75rem;
  label { display: flex; align-items: center; gap: 0.5rem; margin-right: 0.35rem; min-height: 2.6rem; cursor: pointer; }
  input { width: 1.15rem; height: 1.15rem; accent-color: ${ink}; ${focus} }
`;

/** How the blanks stand, by share. The same counts are written out below it. */
export const Meter = styled.div`
  margin-bottom: 1.25rem;
  > div { display: flex; gap: 2px; height: 8px; border-radius: 4px; overflow: hidden; background: #dfe5ef; }
  > div span { min-width: 3px; transition: flex-grow 0.4s; }
  ul { display: flex; flex-wrap: wrap; gap: 0.25rem 1.25rem; margin: 0.55rem 0 0; padding: 0; list-style: none; font-size: 0.9rem; color: ${muted}; }
  li { display: flex; align-items: center; gap: 0.45rem; }
  li i { width: 0.65rem; height: 0.65rem; border-radius: 2px; }
`;

export const Workspace = styled.div`
  display: grid;
  grid-template-columns: minmax(0, 1fr) 380px;
  gap: 1.25rem;
  align-items: start;
  ${wide} { grid-template-columns: minmax(0, 1fr); }
`;

export const Sheet = styled.section`
  ${card}
  margin-bottom: 1.25rem;
  overflow-x: auto;
  dl { display: grid; grid-template-columns: minmax(8rem, 14rem) minmax(0, 1fr); margin: 0; }
  dt { padding: 0.8rem 1rem; font-weight: 600; border-bottom: 1px solid ${line}; }
  dd { margin: 0; border-bottom: 1px solid ${line}; }
  dt:last-of-type, dd:last-of-type { border-bottom: 0; }
  table { width: 100%; border-collapse: collapse; font-size: 0.93rem; }

  thead th { padding: 0.75rem; text-align: left; vertical-align: bottom; font-weight: 600; background: #e8edf6; }
  tbody th { min-width: 8.5rem; max-width: 11rem; padding: 0.75rem; text-align: left; vertical-align: top; }
  td { min-width: 6.5rem; height: 1px; padding: 0; vertical-align: top; }
  tbody tr > * { border-top: 1px solid ${line}; }
  @media (max-width: 600px) {
    dl { grid-template-columns: minmax(0, 2fr) minmax(0, 3fr); }
    td { min-width: 8.5rem; }
  }
`;

export const Cell = styled.button<{ $selected: boolean; $tone: Tone }>`
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  gap: 0.3rem;
  width: 100%;
  height: 100%;
  min-height: 3rem;
  padding: 0.7rem 0.75rem;
  border: 0;
  background: ${({ $selected }) => ($selected ? markerSoft : "transparent")};
  box-shadow: ${({ $selected }) => ($selected ? "inset 0 0 0 2px #dcb500" : "none")};
  color: ${({ $tone }) => ($tone === "not_applicable" ? muted : "inherit")};
  font: inherit;
  text-align: left;
  overflow-wrap: break-word;
  cursor: pointer;
  > span { max-width: 100%; }
  &:hover:not(:disabled) { background: ${({ $selected }) => ($selected ? markerSoft : "#eef2f9")}; }
  &:disabled { cursor: default; }
  &:focus-visible { outline: 3px solid ${link}; outline-offset: -3px; }
`;

export const Badge = styled.span<{ $tone: Tone }>`
  display: inline-flex;
  align-items: center;
  gap: 0.3rem;
  padding: ${({ $tone }) => (tones[$tone].background === "transparent" ? "0" : "0.15rem 0.5rem")};
  border-radius: 5px;
  background: ${({ $tone }) => tones[$tone].background};
  color: ${({ $tone }) => tones[$tone].color};
  font-size: 0.8rem;
  font-weight: ${({ $tone }) => (tones[$tone].background === "transparent" ? 500 : 600)};
  white-space: ${({ $tone }) => (tones[$tone].background === "transparent" ? "nowrap" : "normal")};
  svg { flex: none; }
  ${({ $tone }) => $tone === "pending" && css`
    @media (prefers-reduced-motion: no-preference) { animation: ${pulse} 1.8s ease-in-out infinite; }
  `}
`;

export const Evidence = styled.aside`
  ${card}
  position: sticky;
  top: 1rem;
  max-height: calc(100vh - 2rem);
  overflow-y: auto;
  padding: 1.25rem;
  ${focus}
  h2 { margin: 0 0 0.4rem; font-size: 1.15rem; }
  h3 { margin: 1.25rem 0 0.5rem; font-size: 1rem; }
  p { margin: 0 0 0.75rem; overflow-wrap: anywhere; }
  label { display: block; margin: 1.25rem 0 0.35rem; font-weight: 600; }
  textarea {
    width: 100%; min-height: 4.5rem; margin-bottom: 0.6rem; padding: 0.6rem 0.7rem; border: 1px solid #b4bfd1;
    border-radius: 8px; background: ${paper}; color: inherit; font: inherit; ${focus}
  }
  dl { display: grid; gap: 0.75rem; margin: 1rem 0 0; }
  dd { margin: 0.1rem 0 0; color: ${muted}; font-size: 0.92rem; }
  ${wide} { position: static; max-height: none; scroll-margin-top: 1rem; }
`;

export const BackButton = styled(Button)`
  display: none;
  margin-bottom: 1rem;
  ${wide} { display: inline-block; }
`;

export const Choice = styled.section`
  margin: 0 0 1rem;
  padding: 0.9rem 1rem 1rem;
  border: 1px solid #b4bfd1;
  border-radius: 10px;
  && h3 { margin: 0 0 0.6rem; font-size: 1.35rem; overflow-wrap: anywhere; }
  figure { padding: 0; border: 0; }
  > p { margin: 0; }
  > ${Button} { width: 100%; }
`;

export const Source = styled.figure`
  margin: 0 0 1rem;
  padding: 0.85rem 1rem;
  border: 1px solid ${line};
  border-radius: 8px;
  figcaption { margin-bottom: 0.5rem; font-size: 0.9rem; overflow-wrap: anywhere; }
  figcaption strong { display: block; font-weight: 600; }
  figcaption span { color: ${muted}; }
  blockquote { margin: 0; overflow-wrap: anywhere; }
  p { margin: 0.35rem 0 0; color: ${muted}; font-size: 0.87rem; }
  a { color: ${link}; font-size: 0.92rem; ${focus} }
`;

export const LawBox = styled.section`
  ${card}
  display: grid;
  grid-template-columns: minmax(8rem, 14rem) minmax(0, 1fr);
  gap: 0.5rem 1rem;
  margin-bottom: 1.25rem;
  padding: 1rem;
  h2 { margin: 0; font-size: 1rem; }
  ul { margin: 0; padding: 0; list-style: none; }
  li { max-width: 75ch; margin-bottom: 0.5rem; overflow-wrap: anywhere; }
  p { max-width: 75ch; margin: 0.25rem 0; }
  a { color: ${link}; font-weight: 600; ${focus} }
  summary { width: fit-content; margin-bottom: 0.5rem; color: ${muted}; cursor: pointer; ${focus} }
  small { color: ${muted}; font-size: 0.87rem; }
  @media (max-width: 700px) { grid-template-columns: minmax(0, 1fr); }
`;

export const PhotoCrop = styled.a`
  position: relative;
  display: block;
  overflow: hidden;
  margin-bottom: 0.6rem;
  border-radius: 6px;
  ${focus}
  img { position: absolute; left: 0; width: 100%; }
  svg { position: absolute; inset: 0; width: 100%; height: 100%; }
  polygon { fill: rgb(255 228 92 / 32%); stroke: #dcb500; stroke-width: 5; stroke-linejoin: round; }
`;

export const Activity = styled.details`
  margin-bottom: 1.25rem;
  color: ${muted};
  summary { width: fit-content; max-width: 100%; cursor: pointer; overflow-wrap: anywhere; ${focus} }
  ol { max-height: 14rem; margin: 0.5rem 0 0; padding-left: 1.5rem; overflow-y: auto; font-size: 0.92rem; }
`;

/** Shown until the first blanks arrive. */
export const Reading = styled.ol`
  ${card}
  max-width: 38rem;
  margin: 0;
  padding: 0.5rem 1.25rem;
  list-style: none;
  li { display: flex; align-items: center; gap: 0.7rem; padding: 0.65rem 0; color: ${muted}; overflow-wrap: anywhere; }
  li + li { border-top: 1px solid ${line}; }
  li:last-child { color: ${ink}; font-weight: 600; }
  svg { flex: none; color: ${tones.verified.color}; }
  li:last-child svg { color: ${link}; }
  @media (prefers-reduced-motion: no-preference) { li:last-child svg { animation: ${pulse} 1.8s ease-in-out infinite; } }
`;

export const SignInDialog = styled.dialog`
  width: calc(100% - 2rem);
  max-width: 420px;
  padding: 1.75rem;
  border: 0;
  border-radius: 12px;
  background: ${paper};
  color: ${ink};
  line-height: 1.5;
  &::backdrop { background: rgb(22 33 58 / 50%); }
  h2 { margin: 0 0 0.35rem; font-size: 1.35rem; letter-spacing: -0.01em; }
  p { margin: 0 0 1.1rem; color: ${muted}; }
  label { display: block; margin: 0 0 0.3rem; font-weight: 600; }
  input {
    width: 100%; margin-bottom: 1rem; padding: 0.65rem 0.7rem; border: 1px solid #b4bfd1;
    border-radius: 8px; background: ${paper}; color: inherit; font: inherit; ${focus}
  }
  form ${Button} { width: 100%; }
  footer { display: flex; justify-content: space-between; gap: 0.75rem; margin-top: 0.75rem; }
`;

export const SavedList = styled.section`
  margin-bottom: 2.25rem;
  h2 { margin: 0 0 0.75rem; font-size: 1.25rem; }
  ul { ${card} margin: 0; padding: 0; list-style: none; }
  li { display: flex; flex-wrap: wrap; align-items: center; gap: 0.5rem; padding: 0.7rem 1rem; }
  li + li { border-top: 1px solid ${line}; }
  li span { flex: 1 1 14rem; font-weight: 600; overflow-wrap: anywhere; }
  small { display: block; color: ${muted}; font-weight: 400; }
`;
