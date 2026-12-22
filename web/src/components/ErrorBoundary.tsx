import { Component, type ReactNode } from "react";

import { ErrorBox } from "./ui";

/** An error while drawing a page shows a message in its place; without it React removes the whole app (a blank
 * window). `at`: the address; going to another page starts fresh. */
export class ErrorBoundary extends Component<{ at: string; children: ReactNode }, { error: unknown; at: string }> {
  state = { error: null as unknown, at: this.props.at };

  static getDerivedStateFromError(error: unknown) {
    return { error: error ?? new Error("unknown") };
  }

  static getDerivedStateFromProps(props: { at: string }, state: { at: string }) {
    return props.at === state.at ? null : { error: null, at: props.at };
  }

  render() {
    if (this.state.error == null) return this.props.children;
    return <div className="p-6"><ErrorBox error={this.state.error} onRetry={() => this.setState({ error: null })} /></div>;
  }
}
