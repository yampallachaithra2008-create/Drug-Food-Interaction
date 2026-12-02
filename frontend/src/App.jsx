import { useRef, useState } from "react";

import {
  Activity,
  AlertTriangle,
  Apple,
  ArrowRight,
  Brain,
  CheckCircle2,
  Dna,
  Info,
  Loader2,
  Pill,
  ShieldCheck,
  Sparkles,
  Upload,
  Image as ImageIcon,
} from "lucide-react";

import "./App.css";


function App() {

  // =========================================================
  // STATE
  // =========================================================

  const [inputMode, setInputMode] =
    useState("text");

  const [drug, setDrug] =
    useState("");

  const [food, setFood] =
    useState("");

  const [foodImage, setFoodImage] =
    useState(null);

  const [drugImage, setDrugImage] =
    useState(null);

  const [result, setResult] =
    useState(null);

  const [error, setError] =
    useState("");

  const [loading, setLoading] =
    useState(false);


  const foodInputRef =
    useRef(null);

  const drugInputRef =
    useRef(null);


  // =========================================================
  // IMAGE UPLOAD
  // =========================================================

  const handleImageUpload = (
    event,
    type
  ) => {

    const file =
      event.target.files?.[0];

    if (!file) {
      return;
    }


    if (!file.type.startsWith("image/")) {

      setError(
        "Please upload a valid image file."
      );

      return;
    }


    setError("");


    const imageURL =
      URL.createObjectURL(file);


    if (type === "food") {

      if (foodImage?.url) {

        URL.revokeObjectURL(
          foodImage.url
        );

      }


      setFoodImage({
        file: file,
        url: imageURL,
        name: file.name,
      });

    }


    if (type === "drug") {

      if (drugImage?.url) {

        URL.revokeObjectURL(
          drugImage.url
        );

      }


      setDrugImage({
        file: file,
        url: imageURL,
        name: file.name,
      });

    }
  };


  // =========================================================
  // REMOVE IMAGE
  // =========================================================

  const removeImage = (
    type
  ) => {

    if (type === "food") {

      if (foodImage?.url) {

        URL.revokeObjectURL(
          foodImage.url
        );

      }

      setFoodImage(null);


      if (foodInputRef.current) {

        foodInputRef.current.value =
          "";

      }
    }


    if (type === "drug") {

      if (drugImage?.url) {

        URL.revokeObjectURL(
          drugImage.url
        );

      }

      setDrugImage(null);


      if (drugInputRef.current) {

        drugInputRef.current.value =
          "";

      }
    }
  };


  // =========================================================
  // TEXT PREDICTION
  // =========================================================

  const predictInteraction =
    async () => {

      setError("");
      setResult(null);


      if (
        !food.trim() ||
        !drug.trim()
      ) {

        setError(
          "Please enter both a food name and a drug name."
        );

        return;
      }


      setLoading(true);


      try {

        const response =
          await fetch(
            "http://127.0.0.1:8000/predict",
            {
              method: "POST",

              headers: {
                "Content-Type":
                  "application/json",
              },

              body: JSON.stringify({
                food:
                  food.trim(),

                drug:
                  drug.trim(),
              }),
            }
          );


        const data =
          await response.json();


        if (!response.ok) {

          throw new Error(
            data.detail ||
            "Prediction failed."
          );
        }


        setResult(data);

      }

      catch (err) {

        setError(
          err.message ||
          "Unable to connect to backend."
        );

      }

      finally {

        setLoading(false);

      }
    };


  // =========================================================
  // IMAGE PREDICTION
  // =========================================================

  const analyzeImage = async () => {
    setError("");
    setResult(null);

    if (!foodImage) {
      setError("Please upload a food image.");
      return;
    }

    if (!drugImage) {
      setError("Please upload a drug image.");
      return;
    }

    setLoading(true);

    try {
      const formData = new FormData();

      formData.append("food_image", foodImage.file);
      formData.append("drug_image", drugImage.file);

      const response = await fetch(
        "http://127.0.0.1:8000/predict-from-both-images",
        {
          method: "POST",
          body: formData,
        }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          data.detail ||
          "Image prediction failed."
        );
      }

      setResult(data);
    } catch (err) {
      setError(
        err.message ||
        "Unable to connect to backend."
      );
    } finally {
      setLoading(false);
    }
  };

  // =========================================================
  // ENTER KEY
  // =========================================================

  const handleKeyDown =
    (event) => {

      if (
        event.key === "Enter" &&
        inputMode === "text"
      ) {

        predictInteraction();

      }

    };


  // =========================================================
  // RESULT CLASS
  // =========================================================

  const getOverallClass =
    () => {

      if (!result) {
        return "";
      }


      if (
        result.overall_prediction ===
        "Positive Interaction"
      ) {

        return "interaction-result";

      }


      if (
        result.overall_prediction ===
        "Negative Interaction"
      ) {

        return "safe-result";

      }


      return "uncertain-result";
    };


  // =========================================================
  // RESULT ICON
  // =========================================================

  const getOverallIcon =
    () => {

      if (!result) {

        return (
          <Info size={25} />
        );

      }


      if (
        result.overall_prediction ===
        "Positive Interaction"
      ) {

        return (
          <AlertTriangle
            size={25}
          />
        );

      }


      if (
        result.overall_prediction ===
        "Negative Interaction"
      ) {

        return (
          <CheckCircle2
            size={25}
          />
        );

      }


      return (
        <Info size={25} />
      );
    };


  // =========================================================
  // RENDER
  // =========================================================

  return (

    <div className="app-shell">

      {/* =====================================================
          NAVBAR
      ===================================================== */}

      <nav className="navbar">

        <div className="brand">

          <div className="brand-logo">

            <Brain size={23} />

          </div>


          <div>

            <div className="brand-name">

              DFI
              <span>
                Predict
              </span>

            </div>


            <div className="brand-caption">

              DRUG–FOOD INTERACTION ANALYSIS

            </div>

          </div>

        </div>


        <div className="navbar-right">

          <div className="ai-status">

            <span className="online-dot"></span>

            AI MODEL READY

          </div>

        </div>

      </nav>


      {/* =====================================================
          MAIN
      ===================================================== */}

      <main className="main-container">

        {/* ===================================================
            HERO
        =================================================== */}

        <section className="hero-section">

          <div className="hero-badge">

            <Activity size={13} />

            EXPLAINABLE HEALTHCARE AI

          </div>


          <h1>

            Drug–Food Interaction

            <span>
              Prediction
            </span>

          </h1>


          <p>

            Analyze potential drug–food interactions
            using molecular fingerprints, XGBoost
            and SHAP-based explainable machine learning.

          </p>


          <div className="hero-tech">

            <div>

              <Dna size={13} />

              Molecular Features

            </div>


            <div>

              <Brain size={13} />

              XGBoost

            </div>


            <div>

              <Sparkles size={13} />

              SHAP Explainability

            </div>

          </div>

        </section>


        {/* ===================================================
            AI VISUAL
        =================================================== */}

        <div className="visual-stage">

          <div className="ai-core">

            <div className="core-ring ring-one"></div>

            <div className="core-ring ring-two"></div>

            <div className="core-ring ring-three"></div>


            <div className="core-center">

              <Brain size={27} />

              <span>
                AI
              </span>

            </div>

          </div>

        </div>


        {/* ===================================================
            PREDICTION CARD
        =================================================== */}

        <section className="prediction-card">

          <div className="card-top-line"></div>


          <div className="section-header">

            <div>

              <div className="small-label">

                START ANALYSIS

              </div>


              <h2>

                Analyze an Interaction

              </h2>


              <p>

                Choose an input mode to provide
                the drug and food information.

              </p>

            </div>


            <div className="model-chip">

              <Brain size={17} />

              XGBoost + SHAP

            </div>

          </div>


          {/* =================================================
              INPUT MODE
          ================================================= */}

          <div className="input-mode-selector">

            <button
              type="button"
              className={
                `mode-button ${
                  inputMode === "text"
                    ? "active"
                    : ""
                }`
              }
              onClick={() => {

                setInputMode("text");
                setError("");

              }}
            >

              <span>
                Text Input
              </span>

              <small>
                Enter names
              </small>

            </button>


            <button
              type="button"
              className={
                `mode-button ${
                  inputMode === "image"
                    ? "active"
                    : ""
                }`
              }
              onClick={() => {

                setInputMode("image");
                setError("");

              }}
            >

              <span>
                Image Input
              </span>

              <small>
                Upload images
              </small>

            </button>

          </div>


          {/* =================================================
              TEXT MODE
          ================================================= */}

          {inputMode === "text" && (

            <>

              <div className="input-grid">

                {/* DRUG */}

                <div className="input-box">

                  <div className="input-label">

                    <div className="input-icon drug-icon">

                      <Pill size={22} />

                    </div>


                    <div>

                      <span>
                        DRUG NAME
                      </span>

                      <strong>
                        Medicine
                      </strong>

                    </div>

                  </div>


                  <input
                    type="text"
                    placeholder="e.g. Fenofibrate"
                    value={drug}
                    onChange={(e) =>
                      setDrug(
                        e.target.value
                      )
                    }
                    onKeyDown={
                      handleKeyDown
                    }
                  />

                </div>


                {/* FOOD */}

                <div className="input-box">

                  <div className="input-label">

                    <div className="input-icon food-icon">

                      <Apple size={22} />

                    </div>


                    <div>

                      <span>
                        FOOD NAME
                      </span>

                      <strong>
                        Food
                      </strong>

                    </div>

                  </div>


                  <input
                    type="text"
                    placeholder="e.g. Strawberry"
                    value={food}
                    onChange={(e) =>
                      setFood(
                        e.target.value
                      )
                    }
                    onKeyDown={
                      handleKeyDown
                    }
                  />

                </div>

              </div>


              <button
                type="button"
                className="predict-button"
                onClick={
                  predictInteraction
                }
                disabled={loading}
              >

                {loading ? (

                  <>

                    <Loader2
                      size={19}
                      className="spin"
                    />

                    Analyzing...

                  </>

                ) : (

                  <>

                    Predict Interaction

                    <ArrowRight
                      size={19}
                    />

                  </>

                )}

              </button>


              <div className="secure-note">

                <ShieldCheck size={13} />

                Research prototype •
                Explainable machine learning

              </div>

            </>

          )}


          {/* =================================================
              IMAGE MODE
          ================================================= */}

          {inputMode === "image" && (

            <div className="image-input-section">

              <div className="image-type-section">

                <div className="image-section-title">

                  <span>
                    IMAGE INPUT
                  </span>

                  <strong>
                    Upload food and drug images
                  </strong>

                </div>

              </div>


              <div className="both-images-section">

                <div className="both-image-grid">

                  {/* FOOD IMAGE */}

                  <div>

                    <div className="image-section-title">

                      <span>
                        FOOD
                      </span>

                      <strong>
                        Food Image
                      </strong>

                    </div>


                    {!foodImage ? (

                      <label
                        className="image-upload-area"
                      >

                        <input
                          ref={foodInputRef}
                          type="file"
                          accept="image/*"
                          onChange={(e) =>
                            handleImageUpload(
                              e,
                              "food"
                            )
                          }
                        />

                        <div className="upload-icon">

                          <Apple size={22} />

                        </div>

                        <strong>
                          Upload Food Image
                        </strong>

                        <span>
                          JPG, PNG or WEBP
                        </span>

                      </label>

                    ) : (

                      <div
                        className="image-upload-area"
                      >

                        <div
                          className="image-preview-container"
                        >

                          <img
                            src={foodImage.url}
                            alt="Uploaded food"
                            className="image-preview"
                          />

                          <div
                            className="image-preview-info"
                          >

                            <strong>
                              {foodImage.name}
                            </strong>

                            <span>
                              Food image uploaded
                            </span>

                            <button
                              type="button"
                              onClick={() =>
                                removeImage("food")
                              }
                            >
                              Remove image
                            </button>

                          </div>

                        </div>

                      </div>

                    )}

                  </div>


                  {/* DRUG IMAGE */}

                  <div>

                    <div className="image-section-title">

                      <span>
                        DRUG
                      </span>

                      <strong>
                        Drug Image
                      </strong>

                    </div>


                    {!drugImage ? (

                      <label
                        className="image-upload-area"
                      >

                        <input
                          ref={drugInputRef}
                          type="file"
                          accept="image/*"
                          onChange={(e) =>
                            handleImageUpload(
                              e,
                              "drug"
                            )
                          }
                        />

                        <div className="upload-icon">

                          <Pill size={22} />

                        </div>

                        <strong>
                          Upload Drug Image
                        </strong>

                        <span>
                          JPG, PNG or WEBP
                        </span>

                      </label>

                    ) : (

                      <div
                        className="image-upload-area"
                      >

                        <div
                          className="image-preview-container"
                        >

                          <img
                            src={drugImage.url}
                            alt="Uploaded drug"
                            className="image-preview"
                          />

                          <div
                            className="image-preview-info"
                          >

                            <strong>
                              {drugImage.name}
                            </strong>

                            <span>
                              Drug image uploaded
                            </span>

                            <button
                              type="button"
                              onClick={() =>
                                removeImage("drug")
                              }
                            >
                              Remove image
                            </button>

                          </div>

                        </div>

                      </div>

                    )}

                  </div>

                </div>

              </div>


              <button
                type="button"
                className="predict-button image-analyze-button"
                onClick={analyzeImage}
                disabled={loading}
              >

                {loading ? (

                  <>
                    <Loader2
                      size={19}
                      className="spin"
                    />

                    Analyzing...
                  </>

                ) : (

                  <>
                    <ImageIcon size={18} />

                    Analyze Images

                    <ArrowRight size={18} />
                  </>

                )}

              </button>


              <div className="secure-note">

                <ShieldCheck size={13} />

                Food and drug images are processed by the
                research prototype.

              </div>

            </div>

          )}


          {/* =================================================
              ERROR
          ================================================= */}

          {error && (

            <div className="error-card">

              <div className="error-icon">

                <AlertTriangle
                  size={18}
                />

              </div>


              <div>

                <strong>
                  Prediction Error
                </strong>

                <p>
                  {error}
                </p>

              </div>

            </div>

          )}

        </section>


        {/* ===================================================
            RESULTS
        =================================================== */}

        {result && (

          <section
            className="results-section"
          >

            {/* =================================================
                DETECTED INPUT
            ================================================= */}

            {(result.detected_food ||
              result.detected_drug) && (

              <div className="detected-input-card">

                <div>

                  <span>
                    DETECTED INPUT
                  </span>


                  {result.detected_food && (

                    <p>

                      <Apple
                        size={16}
                      />

                      Food:

                      <strong>
                        {result.detected_food}
                      </strong>

                    </p>

                  )}


                  {result.detected_drug && (

                    <p>

                      <Pill
                        size={16}
                      />

                      Drug:

                      <strong>
                        {result.detected_drug}
                      </strong>

                    </p>

                  )}

                </div>


                {result.recognition_confidence !==
                  undefined && (

                  <div className="recognition-confidence">

                    <span>
                      FOOD RECOGNITION
                    </span>

                    <strong>

                      {Number(
                        result.recognition_confidence
                      ).toFixed(2)}
                      %

                    </strong>

                  </div>

                )}

              </div>

            )}


            {/* =================================================
                OVERALL RESULT
            ================================================= */}

            <div
              className={
                `overall-result ${
                  getOverallClass()
                }`
              }
            >

              <div className="overall-icon">

                {getOverallIcon()}

              </div>


              <div>

                <span>
                  OVERALL PREDICTION
                </span>


                <h2>

                  {result.overall_prediction}

                </h2>


                <p>

                  Based on the predictions
                  across the detected food
                  constituent(s).

                </p>

              </div>

            </div>


            {/* =================================================
                STATISTICS
            ================================================= */}

            <div className="result-stats">

              <div className="stat-card">

                <span>
                  FOOD COMPOUNDS
                </span>

                <strong>

                  {result.number_of_compounds}

                </strong>

              </div>


              <div className="stat-card">

                <span>
                  POSITIVE
                </span>

                <strong>

                  {result.positive_count}

                </strong>

              </div>


              <div className="stat-card">

                <span>
                  NEGATIVE
                </span>

                <strong>

                  {result.negative_count}

                </strong>

              </div>

            </div>


            {/* =================================================
                COMPOUND RESULTS
            ================================================= */}

            <div className="compound-results">

              <div className="results-heading">

                <div>

                  <span>
                    DETAILED ANALYSIS
                  </span>

                  <h3>
                    Compound-wise Predictions
                  </h3>

                </div>

              </div>


              {result.results?.map(
                (item, index) => {

                  const isPositive =
                    Number(
                      item.prediction
                    ) === 1;


                  return (

                    <div
                      className="compound-card"
                      key={index}
                    >

                      {/* --------------------------------------
                          HEADER
                      -------------------------------------- */}

                      <div className="compound-header">

                        <div>

                          <span>
                            FOOD COMPOUND
                          </span>

                          <h4>
                            {item.food_compound}
                          </h4>

                        </div>


                        <div
                          className={
                            `prediction-pill ${
                              isPositive
                                ? "positive"
                                : "negative"
                            }`
                          }
                        >

                          {isPositive
                            ? "Positive Interaction"
                            : "Negative Interaction"}

                        </div>

                      </div>


                      {/* --------------------------------------
                          PROBABILITIES
                      -------------------------------------- */}

                      <div className="probability-grid">

                        <div>

                          <span>
                            Positive Probability
                          </span>

                          <strong>

                            {(
                              Number(
                                item.positive_probability
                              ) * 100
                            ).toFixed(2)}
                            %

                          </strong>

                        </div>


                        <div>

                          <span>
                            Negative Probability
                          </span>

                          <strong>

                            {(
                              Number(
                                item.negative_probability
                              ) * 100
                            ).toFixed(2)}
                            %

                          </strong>

                        </div>

                      </div>


                      {/* --------------------------------------
                          SHAP
                      -------------------------------------- */}

                      {item.shap &&
                        item.shap.length > 0 && (

                        <details
                          className="shap-details"
                        >

                          <summary>

                            <Sparkles
                              size={16}
                            />

                            View SHAP Explanation

                          </summary>


                          <div className="shap-explanation-intro">
                            <strong>Factors influencing the model prediction</strong>
                            <p>
                              Each value shows how a molecular fingerprint feature
                              contributes to the model output. Positive values increase
                              the output; negative values decrease it.
                            </p>
                          </div>

                          <div className="shap-chart">
                            {item.shap.map((shapItem, shapIndex) => {
                              const shapValue = Number(shapItem.shap_value) || 0;
                              const maxShapValue = Math.max(
                                ...item.shap.map((entry) =>
                                  Math.abs(Number(entry.shap_value) || 0)
                                ),
                                0.000001
                              );
                              const featureMatch = String(shapItem.feature).match(
                                /^(drug|food)_fp_(\d+)$/i
                              );
                              const featureLabel = featureMatch
                                ? `${featureMatch[1].toLowerCase() === "drug" ? "Drug" : "Food"} molecular feature (${featureMatch[2]})`
                                : shapItem.feature;

                              return (
                                <div className="shap-chart-row" key={shapIndex}>
                                  <div className="shap-row-heading">
                                    <span>{featureLabel}</span>
                                    <strong>
                                      {shapValue > 0 ? "+" : ""}
                                      {shapValue.toFixed(4)}
                                    </strong>
                                  </div>

                                  <div className="shap-bar-track">
                                    <div className="shap-bar-center" />
                                    <div
                                      className={`shap-bar ${
                                        shapValue >= 0 ? "positive" : "negative"
                                      }`}
                                      style={{
                                        width: `${(Math.abs(shapValue) / maxShapValue) * 50}%`,
                                        left: shapValue >= 0 ? "50%" : "auto",
                                        right: shapValue < 0 ? "50%" : "auto",
                                      }}
                                    />
                                  </div>
                                </div>
                              );
                            })}
                          </div>

                          <div className="shap-legend">
                            <span><i className="shap-legend-negative" /> Decreases model output</span>
                            <span><i className="shap-legend-positive" /> Increases model output</span>
                          </div>

                          <p className="shap-note">
                            Fingerprint indices identify encoded molecular features;
                            they are not compound names. The chart shows model
                            contributions, not clinical risk or interaction severity.
                          </p>

                        </details>

                      )}

                    </div>

                  );

                }
              )}

            </div>


            {/* =================================================
                DISCLAIMER
            ================================================= */}

            <div className="disclaimer-card">

              <Info size={18} />

              <div>

                <strong>
                  Research Prototype
                </strong>

                <p>

                  This prediction is generated
                  by a machine-learning model and
                  should not be used as a substitute
                  for professional medical advice.

                </p>

              </div>

            </div>

          </section>

        )}

      </main>

    </div>

  );
}


export default App;