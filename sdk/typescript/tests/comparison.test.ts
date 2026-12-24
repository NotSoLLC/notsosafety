// Compile against the installed package without sending a request.
import type { Scanner } from 'notsosafety';

declare const scanner: Scanner;
const policies = ['relaxed', 'strict'] as const;

scanner.scan({ text: 'Example', stopOnFlag: true });
scanner.scanPolicies({ text: 'Example', policies });
scanner.scanPolicies({ text: 'Example' }, { policies, stopOnFlag: false });

// @ts-expect-error Policy comparisons must score all checks.
scanner.scanPolicies({ text: 'Example', policies, stopOnFlag: true });
// @ts-expect-error The two-argument overload has the same restriction.
scanner.scanPolicies({ text: 'Example' }, { policies, stopOnFlag: true });

const earlyExit = { text: 'Example', stopOnFlag: true } as const;
scanner.scan(earlyExit);
// @ts-expect-error A variable can carry a scan-only flag into the input argument.
scanner.scanPolicies(earlyExit, { policies });
