import { Comparison } from "./Comparison";
import { Playground } from "./Playground";

export function App() {
  return (
    <main>
      <header>
        <h1>SupportIQ</h1>
        <p>Suggests a product queue for a customer complaint written in English.</p>
      </header>
      <Playground />
      <Comparison />
      <footer>
        Trained on public CFPB complaints from January to August 2025. It knows five products, so
        a complaint about anything else, such as a mortgage, is still assigned to one of them.
      </footer>
    </main>
  );
}
