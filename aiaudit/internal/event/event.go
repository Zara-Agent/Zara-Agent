// Package event defines the normalized event format used across live and at-rest analysis.
package event

import (
	"encoding/json"
	"time"
)

// Event is the single normalized record for all agent activity.
// The same struct is produced by live hooks/plugins/logs and by
// parsing saved session artifacts, so the same rules apply to both.
type Event struct {
	ID          string            `json:"id"`
	Timestamp   time.Time         `json:"timestamp"`
	Agent       string            `json:"agent"`      // e.g. "claude-code", "cursor", "cline"
	AgentType   string            `json:"agent_type"` // desktop|cli|ide|gateway
	SessionID   string            `json:"session_id"`
	Source      string            `json:"source"`     // hook|plugin|log|artifact
	Kind        string            `json:"kind"`       // tool_call|prompt|response|file_write|shell_exec|...
	Action      string            `json:"action"`     // specific action/tool name
	Path        string            `json:"path,omitempty"`
	Command     string            `json:"command,omitempty"`
	Input       string            `json:"input,omitempty"`
	Output      string            `json:"output,omitempty"`
	Blocked     bool              `json:"blocked,omitempty"`
	BlockReason string            `json:"block_reason,omitempty"`
	Meta        map[string]string `json:"meta,omitempty"`
}

// Marshal serializes as NDJSON (newline-delimited JSON) — one object per line.
func (e *Event) Marshal() ([]byte, error) {
	b, err := json.Marshal(e)
	if err != nil {
		return nil, err
	}
	b = append(b, '\n')
	return b, nil
}

// UnmarshalLine parses a single NDJSON line into an Event.
func UnmarshalLine(line []byte) (*Event, error) {
	var e Event
	if err := json.Unmarshal(line, &e); err != nil {
		return nil, err
	}
	return &e, nil
}
