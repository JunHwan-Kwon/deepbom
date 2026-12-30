import {canonicalJson} from './report-utils.js';
import {sha256TextHex} from './sha256-sync.js';
export const REVIEW_RECORD_SCHEMA='deepbom.reviewer_record.v1';
const hash=/^[a-f0-9]{64}$/;
export function sealReviewerRecord(body){
 const bytes=canonicalJson(body);return {...JSON.parse(bytes),record_sha256:sha256TextHex(bytes)};
}
// Check content integrity before extending or asynchronously exporting a review.
// This is not source authentication. Return an owned snapshot, never caller data.
export function copyCheckedReviewerRecord(record){
 if(!record||record.schema!==REVIEW_RECORD_SCHEMA||!hash.test(record.record_sha256||''))throw Error('Invalid review record. Rebuild it from the selected evidence.');
 const {record_sha256,...body}=record,bytes=canonicalJson(body);
 if(sha256TextHex(bytes)!==record_sha256)throw Error('Review record digest mismatch. Rebuild it from the selected evidence.');
 return {...JSON.parse(bytes),record_sha256};
}
