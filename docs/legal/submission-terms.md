# Miner submission terms

These terms are in effect and govern all miner submissions evaluated or
rewarded on SN97 Goldsplit. They establish the operator's unrestricted right to
evaluate, modify, integrate, and commercially operate submitted work — including
in hosted inference services, dedicated deployments, and derivative products —
with subnet emissions as the sole and complete compensation. The repository's
[Apache-2.0 license](https://github.com/goldsplit-ai/goldsplit/blob/main/LICENSE) covers the
repository code; these terms govern miner submissions.

## 1. Acceptance

Submitting a bundle to the subnet by committing its content hash and fetch URL
through the `goldsplit chain-submit` path, or participating in subnet
evaluation and receiving emissions, constitutes acceptance of these terms for
that submission and any prior submissions rewarded on the subnet. Admission is
limited to one evaluated submission per registered hotkey (infrastructure faults
do not spend the hotkey), and GPU evaluation is funded via Gamma; admission does
not purchase a qualification result or a reward claim.

## 2. License grant to the operator

For each submission, you grant the subnet operator a **perpetual, irrevocable,
worldwide, non-exclusive, royalty-free, sublicensable, transferable license**
to use, reproduce, modify, adapt, create derivative works of, distribute,
publicly perform and display, and commercially exploit the submission and its
derivatives, alone or combined with other software, in hosted inference
services, dedicated deployments, and any other commercial or non-commercial
offering.

## 3. Compensation

Subnet emissions earned under the active scoring and incentive mechanism are
the **sole and complete compensation** for a submission and for every right
granted under these terms. No royalty, revenue share, or other payment is owed
for use of a submission, including commercial use in an inference service.

## 4. Your representations

By submitting, you represent that:

1. the submission is your original work, or you have sufficient rights to
   submit it and make these grants;
2. the submission includes third-party code only when its license permits the
   submission and grant, and you have complied with that license;
3. the submission contains no code intended to subvert evaluation, exfiltrate
   data, damage systems, or interfere with other participants; and
4. you have authority to bind the entity for which you submit, if any.

The validator's static policy, isolation, and audit controls are independent of
these representations. See the [threat model](../security/threat-model.md).

## 5. Rights retained by the submitter

You retain copyright in your submission. The grant above is a license, not an
assignment. These terms do not restrict your right to use, publish, or license
your own work elsewhere. Copy detection and settlement determine what earns on
the subnet; they do not prohibit off-subnet use of your own work.

## 6. Revealed bundles

After reveal, a bundle's fetch URL is public chain data. Public visibility
allows verification and subnet participation, and the operator may sublicense
revealed submissions as needed to operate, verify, and improve the subnet and
its inference stack.

## 7. Updates

The subnet operator may update these terms at any time by publishing a revised
version in this repository.
