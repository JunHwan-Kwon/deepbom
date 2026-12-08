import {decodeBomInput,validateAuthoring} from './bom-authoring-source.js';
export const BOM_AUTHORING_ARGUMENTS={bom_variant:{type:'string',enum:['standard','extended'],default:'extended',description:'Native standard fields only, or a standards-valid Extended BOM with all analysis JSON embedded.'},bom_input:{type:'string',maxLength:65536,description:'Optional completed SOURCES.md or deepbom.bom_input.v1 JSON text, maximum 128 KiB UTF-8. Include the exact artifact SHA-256 and artifact-set SHA-256 returned by analysis. Declarations remain unverified and are validated in the browser before export.'},output_format:{type:'string',enum:['cyclonedx','spdx','spdx-3.0.1']}};
export function validateRemoteBomInput(args){
 if(args.bom_variant!==undefined&&!['standard','extended'].includes(args.bom_variant))throw Error('Unsupported BOM variant');
 if(args.output_format!==undefined&&!['cyclonedx','spdx','spdx-3.0.1'].includes(args.output_format))throw Error('Unsupported BOM output_format');
 if(args.product_bom&&args.output_format&&args.output_format!=='cyclonedx')throw Error('Product BOM integration requires CycloneDX');
 if(args.bom_input===undefined)return;
 if(typeof args.bom_input!=='string'||args.bom_input.length>65536||new TextEncoder().encode(args.bom_input).length>128*1024)throw Error('Remote BOM input must be text within 65536 characters and 128 KiB');
 const input=decodeBomInput(args.bom_input);
 if(input?.schema!=='deepbom.bom_input.v1'||!['cyclonedx-1.7','spdx-2.3','spdx-3.0.1'].includes(input.standard)||!/^[a-f0-9]{64}$/.test(input.artifact_sha256||'')||!(input.artifact_set_sha256===null||/^[a-f0-9]{64}$/.test(input.artifact_set_sha256||'')))throw Error('Expected an artifact-bound BOM declaration');
 validateAuthoring(input);
 if(args.expected_sha256&&input.artifact_sha256!==args.expected_sha256.toLowerCase())throw Error('Declaration and expected artifact SHA-256 differ');
 const format={'cyclonedx-1.7':'cyclonedx','spdx-2.3':'spdx','spdx-3.0.1':'spdx-3.0.1'}[input.standard];
 if(args.output_format&&args.output_format!==format)throw Error('Declaration standard differs from output_format');
 if(args.product_bom&&format!=='cyclonedx')throw Error('Product BOM integration requires CycloneDX');
}
