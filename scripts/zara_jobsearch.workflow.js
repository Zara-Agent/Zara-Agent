import { workflow, node, trigger, newCredential, expr } from '@n8n/workflow-sdk';

// Zara Job Search — on-demand chain (v2, jsCode as plain template string)
// GET /webhook/job-search?query=...&location=...&limit=...
const webhookTrigger = trigger({
  type: 'n8n-nodes-base.webhook',
  version: 2.1,
  config: {
    name: 'Job Search Webhook',
    parameters: { httpMethod: 'GET', path: 'job-search', responseMode: 'responseNode', authentication: 'none' },
  },
  output: [{ query: 'python developer', location: 'Mumbai', limit: 8 }],
});

const setParams = node({
  type: 'n8n-nodes-base.set',
  version: 3.4,
  config: {
    name: 'Set Params',
    parameters: {
      mode: 'manual',
      includeOtherFields: false,
      assignments: { assignments: [
        { id: 'query', name: 'query', value: expr('{{ $json.query ?? "software developer" }}'), type: 'string' },
        { id: 'location', name: 'location', value: expr('{{ $json.location ?? "" }}'), type: 'string' },
        { id: 'limit', name: 'limit', value: expr('{{ Number($json.limit ?? 8) }}'), type: 'number' },
      ] },
    },
  },
  output: [{ query: 'python developer', location: 'Mumbai', limit: 8 }],
});

const fetchJobs = node({
  type: 'n8n-nodes-base.httpRequest',
  version: 4.4,
  config: {
    name: 'Fetch Jobs (JSearch)',
    parameters: {
      method: 'GET',
      url: 'https://jsearch.p.rapidapi.com/search',
      authentication: 'genericCredentialType',
      genericAuthType: 'httpHeaderAuth',
      sendQuery: true,
      queryParameters: { parameters: [
        { name: 'query', value: expr("{{ ($('Set Params').item.json.location) ? ($('Set Params').item.json.query + ' in ' + $('Set Params').item.json.location) : $('Set Params').item.json.query }}") },
        { name: 'num_pages', value: '1' },
      ] },
      sendHeaders: true,
      headerParameters: { parameters: [ { name: 'X-RapidAPI-Host', value: 'jsearch.p.rapidapi.com' } ] },
      options: {},
    },
    credentials: { httpHeaderAuth: newCredential('RapidAPI Key') },
  },
  output: [{ data: [{ job_title: 'Python Developer', employer_name: 'Acme', job_apply_link: 'https://x', job_city: 'Mumbai', job_country: 'India' }] }],
});

const tailor = node({
  type: 'n8n-nodes-base.code',
  version: 2.3,
  config: {
    name: 'Rank + Tailor (Ollama)',
    parameters: {
      mode: 'runOnceForAllItems',
      jsCode: `const raw = $input.first().json;
const all = (raw.data || raw.jobs || []).slice(0, 25).map(j => ({
  title: j.job_title, company: j.employer_name,
  location: [j.job_city, j.job_state, j.job_country].filter(Boolean).join(", "),
  url: j.job_apply_link, type: j.job_employment_type,
  posted: j.job_posted_at_datetime_utc || j.job_posted_at || "",
  desc: (j.job_description || "").slice(0, 400),
}));
const q = $("Set Params").item.json.query;
const lim = $("Set Params").item.json.limit || 8;
let ranked = all;
try {
  const resp = await this.helpers.httpRequest({
    method: "POST", url: "http://localhost:11434/api/chat",
    headers: { "Content-Type": "application/json" },
    body: { model: "gemma4:31b-cloud", stream: false, format: "json",
      messages: [
        { role: "system", content: "You rank job postings by relevance to the user query. Return JSON: {\\"jobs\\":[{\\"title\\",\\"company\\",\\"location\\",\\"url\\",\\"type\\",\\"why\\"}]}. why <= 12 words. Only return jobs from the input." },
        { role: "user", content: "Query: " + q + "\\nJobs:\\n" + JSON.stringify(all.slice(0, 20)) }
      ] }, json: true, timeout: 90000,
  });
  ranked = JSON.parse(resp.message.content).jobs || all;
} catch (e) { ranked = all; }
return [{ json: { jobs: ranked.slice(0, lim), count: ranked.length, query: q } }];`,
    },
  },
  output: [{ jobs: [{ title: 'Python Developer', company: 'Acme', location: 'Mumbai, India', url: 'https://x', type: 'fulltime', why: 'Matches Python query' }], count: 5, query: 'python developer' }],
});

const respond = node({
  type: 'n8n-nodes-base.respondToWebhook',
  version: 1.1,
  config: {
    name: 'Respond JSON',
    parameters: {
      responseCode: 200,
      responseHeaders: { entries: [{ name: 'Content-Type', value: 'application/json' }] },
      responseData: expr('{{ $json }}'),
      contentType: 'json',
    },
  },
  output: [{ jobs: [] }],
});

export default workflow('zara-job-search', 'Zara Job Search')
  .add(webhookTrigger).to(setParams).to(fetchJobs).to(tailor).to(respond);