// JSON names mapped to normative sections at the schema's pinned official revision.
export const spdx23FieldSections={
  '6.1':'spdxVersion','6.2':'dataLicense','6.3':'SPDXID','6.4':'name','6.5':'documentNamespace','6.6':'externalDocumentRefs',
  '6.7':'creationInfo.licenseListVersion','6.8':'creationInfo.creators','6.9':'creationInfo.created','6.10':'creationInfo.comment','6.11':'comment',
  ...Object.fromEntries(['name','SPDXID','versionInfo','packageFileName','supplier','originator','downloadLocation','filesAnalyzed','packageVerificationCode','checksums','homepage','sourceInfo','licenseConcluded','licenseInfoFromFiles','licenseDeclared','licenseComments','copyrightText','summary','description','comment','externalRefs','externalRefs.comment','attributionTexts','primaryPackagePurpose','releaseDate','builtDate','validUntilDate'].map((name,i)=>[`7.${i+1}`,`packages.${name}`])),
  ...Object.fromEntries(['fileName','SPDXID','fileTypes','checksums','licenseConcluded','licenseInfoInFiles','licenseComments','copyrightText','artifactOfs.name','artifactOfs.projectHomePage','artifactOfs','comment','noticeText','fileContributors','attributionTexts','fileDependencies'].map((name,i)=>[`8.${i+1}`,`files.${name}`])),
  ...Object.fromEntries(['SPDXID','snippetFromFile','ranges','ranges','licenseConcluded','licenseInfoInSnippets','licenseComments','copyrightText','comment','name','attributionTexts'].map((name,i)=>[`9.${i+1}`,`snippets.${name}`])),
  ...Object.fromEntries(['licenseId','extractedText','name','seeAlsos','comment'].map((name,i)=>[`10.${i+1}`,`hasExtractedLicensingInfos.${name}`])),
  '11.1':'relationships','11.2':'relationships.comment',
  '12.1':'annotations.annotator','12.2':'annotations.annotationDate','12.3':'annotations.annotationType','12.5':'annotations.comment',
  '13.1':'revieweds.reviewer','13.2':'revieweds.reviewDate','13.3':'revieweds.comment',
};
