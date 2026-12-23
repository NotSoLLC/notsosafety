import { Scanner } from 'notsosafety';

const scanner = Scanner.remote({
  baseURL: process.env.NOTSOSAFETY_URL ?? 'http://127.0.0.1:8080',
  apiKey: process.env.NOTSOSAFETY_API_KEY,
});

try {
  const result = process.argv[2]
    ? await scanner.scan(process.argv[2], { text: 'Caption supplied with the upload' })
    : await scanner.scan({ text: 'A walk in the park.' });
  console.log(result.decision, result.coverage);
} finally {
  await scanner.close();
}
