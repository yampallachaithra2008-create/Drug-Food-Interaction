import { useEffect, useRef, useState } from "react";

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
  Image as ImageIcon,
} from "lucide-react";

import "./App.css";

// =========================================================
// COMPACT SCROLLABLE AUTOCOMPLETE INPUT
// =========================================================
function AutocompleteInput({
  value,
  onChange,
  options,
  placeholder,
  onEnter,
  style,
}) {
  const [isOpen, setIsOpen] = useState(false);
  const [highlightedIndex, setHighlightedIndex] = useState(-1);
  const wrapperRef = useRef(null);

  // Close dropdown when clicking outside
  useEffect(() => {
    const handleClickOutside = (event) => {
      if (wrapperRef.current && !wrapperRef.current.contains(event.target)) {
        setIsOpen(false);
        setHighlightedIndex(-1);
      }
    };
    document.addEventListener("mousedown", handleClickOutside);
    return () => document.removeEventListener("mousedown", handleClickOutside);
  }, []);

  // Filter & prioritize prefix matches, capped at 25 items for fast scrolling
  const query = value.trim().toLowerCase();
  const filteredOptions = (() => {
    if (!query) return options.slice(0, 25);
    const startsWith = [];
    const contains = [];
    for (const opt of options) {
      const lower = opt.toLowerCase();
      if (lower.startsWith(query)) startsWith.push(opt);
      else if (lower.includes(query)) contains.push(opt);
    }
    return [...startsWith, ...contains].slice(0, 25);
  })();

  const handleSelect = (option) => {
    onChange(option);
    setIsOpen(false);
    setHighlightedIndex(-1);
  };

  const handleKeyDown = (e) => {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      setIsOpen(true);
      setHighlightedIndex((prev) =>
        prev < filteredOptions.length - 1 ? prev + 1 : 0
      );
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setHighlightedIndex((prev) =>
        prev > 0 ? prev - 1 : filteredOptions.length - 1
      );
    } else if (e.key === "Enter") {
      if (isOpen && highlightedIndex >= 0 && filteredOptions[highlightedIndex]) {
        e.preventDefault();
        handleSelect(filteredOptions[highlightedIndex]);
      } else {
        setIsOpen(false);
        if (onEnter) onEnter();
      }
    } else if (e.key === "Escape") {
      setIsOpen(false);
      setHighlightedIndex(-1);
    }
  };

  return (
    <div ref={wrapperRef} style={{ position: "relative", width: "100%" }}>
      <input
        type="text"
        autoComplete="off"
        placeholder={placeholder}
        value={value}
        style={style}
        onFocus={() => setIsOpen(true)}
        onChange={(e) => {
          onChange(e.target.value);
          setIsOpen(true);
          setHighlightedIndex(-1);
        }}
        onKeyDown={handleKeyDown}
      />

      {isOpen && filteredOptions.length > 0 && (
        <ul
          style={{
            position: "absolute",
            top: "calc(100% + 6px)",
            left: 0,
            right: 0,
            maxHeight: "210px",
            overflowY: "auto",
            backgroundColor: "#ffffff",
            border: "1px solid #cbd5e1",
            borderRadius: "12px",
            boxShadow: "0 12px 28px rgba(15, 23, 42, 0.14)",
            margin: 0,
            padding: "6px",
            listStyle: "none",
            zIndex: 999,
          }}
        >
          {filteredOptions.map((item, idx) => {
            const isHighlighted = idx === highlightedIndex;
            const isSelected = item.toLowerCase() === query;

            return (
              <li
                key={item}
                onMouseDown={(e) => {
                  e.preventDefault();
                  handleSelect(item);
                }}
                onMouseEnter={() => setHighlightedIndex(idx)}
                style={{
                  padding: "8px 12px",
                  borderRadius: "8px",
                  fontSize: "13.5px",
                  fontWeight: isSelected ? 600 : 500,
                  color: isHighlighted || isSelected ? "#0f766e" : "#1e293b",
                  backgroundColor:
                    isHighlighted || isSelected ? "#f0fdfa" : "transparent",
                  cursor: "pointer",
                  textAlign: "left",
                  transition: "background-color 0.12s ease",
                }}
              >
                {item}
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}

function App() {
  // =========================================================
  // STATE
  // =========================================================
  const [inputMode, setInputMode] = useState("text");
  const [drug, setDrug] = useState("");
  const [food, setFood] = useState("");
  const [foodImage, setFoodImage] = useState(null);
  const [drugImage, setDrugImage] = useState(null);
  const [drugOptions, setDrugOptions] = useState([]);
  const [foodOptions, setFoodOptions] = useState([]);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  const foodInputRef = useRef(null);
  const drugInputRef = useRef(null);

  // =========================================================
  // LOAD AUTOCOMPLETE OPTIONS
  // =========================================================
  useEffect(() => {
    fetch("http://127.0.0.1:8000/options")
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (data?.drugs) setDrugOptions(data.drugs);
        if (data?.foods) setFoodOptions(data.foods);
      })
      .catch(() => {
        // Silently ignore if backend is still starting up
      });
  }, []);

  // =========================================================
  // IMAGE UPLOAD
  // =========================================================
  const handleImageUpload = (event, type) => {
    const file = event.target.files?.[0];
    if (!file) return;

    if (!file.type.startsWith("image/")) {
      setError("Please upload a valid image file.");
      return;
    }

    setError("");
    const imageURL = URL.createObjectURL(file);

    if (type === "food") {
      if (foodImage?.url) URL.revokeObjectURL(foodImage.url);
      setFoodImage({ file, url: imageURL, name: file.name });
    }

    if (type === "drug") {
      if (drugImage?.url) URL.revokeObjectURL(drugImage.url);
      setDrugImage({ file, url: imageURL, name: file.name });
    }
  };

  // =========================================================
  // REMOVE IMAGE
  // =========================================================
  const removeImage = (type) => {
    if (type === "food") {
      if (foodImage?.url) URL.revokeObjectURL(foodImage.url);
      setFoodImage(null);
      if (foodInputRef.current) foodInputRef.current.value = "";
    }

    if (type === "drug") {
      if (drugImage?.url) URL.revokeObjectURL(drugImage.url);
      setDrugImage(null);
      if (drugInputRef.current) drugInputRef.current.value = "";
    }
  };

  // =========================================================
  // TEXT PREDICTION
  // =========================================================
  const predictInteraction = async () => {
    setError("");
    setResult(null);

    const queryFood = food.trim();
    const queryDrug = drug.trim();

    if (!queryFood || !queryDrug) {
      setError("Please enter both a food name and a drug name.");
      return;
    }

    setLoading(true);

    try {
      const response = await fetch("http://127.0.0.1:8000/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ food: queryFood, drug: queryDrug }),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Prediction failed.");
      }

      setResult(data);
    } catch (err) {
      setError(err.message || "Unable to connect to backend.");
    } finally {
      setLoading(false);
    }
  };

  // =========================================================
  // IMAGE PREDICTION (BOTH IMAGES OR SINGLE IMAGE + TEXT)
  // =========================================================
  const analyzeImage = async () => {
    setError("");
    setResult(null);

    if (!foodImage && !drugImage) {
      setError("Please upload at least one image (food image, drug image, or both).");
      return;
    }

    if (foodImage && !drugImage && !drug.trim()) {
      setError("Please also upload a drug image OR type the drug name below.");
      return;
    }

    if (drugImage && !foodImage && !food.trim()) {
      setError("Please also upload a food image OR type the food name below.");
      return;
    }

    setLoading(true);

    try {
      let endpoint = "http://127.0.0.1:8000/predict-from-both-images";
      const formData = new FormData();

      if (foodImage && drugImage) {
        endpoint = "http://127.0.0.1:8000/predict-from-both-images";
        formData.append("food_image", foodImage.file);
        formData.append("drug_image", drugImage.file);
      } else if (foodImage) {
        endpoint = "http://127.0.0.1:8000/predict-from-food-image";
        formData.append("food_image", foodImage.file);
        formData.append("drug", drug.trim());
      } else {
        endpoint = "http://127.0.0.1:8000/predict-from-drug-image";
        formData.append("food", food.trim());
        formData.append("drug_image", drugImage.file);
      }

      const response = await fetch(endpoint, {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Image prediction failed.");
      }

      setResult(data);
    } catch (err) {
      setError(err.message || "Unable to connect to backend.");
    } finally {
      setLoading(false);
    }
  };

  // =========================================================
  // RESULT CLASS & ICON
  // =========================================================
  const getOverallClass = () => {
    if (!result) return "";
    if (result.overall_prediction === "Positive Interaction") return "interaction-result";
    if (result.overall_prediction === "Negative Interaction") return "safe-result";
    return "uncertain-result";
  };

  const getOverallIcon = () => {
    if (!result) return <Info size={25} />;
    if (result.overall_prediction === "Positive Interaction") return <AlertTriangle size={25} />;
    if (result.overall_prediction === "Negative Interaction") return <CheckCircle2 size={25} />;
    return <Info size={25} />;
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
              DFI<span>Predict</span>
            </div>
            <div className="brand-caption">DRUG–FOOD INTERACTION ANALYSIS</div>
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
            Drug–Food Interaction <span>Prediction</span>
          </h1>

          <p>
            Analyze potential drug–food interactions using molecular fingerprints,
            XGBoost and SHAP-based explainable machine learning.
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
              <span>AI</span>
            </div>
          </div>
        </div>

        {/* ===================================================
            PREDICTION CARD
        =================================================== */}
        <section className="prediction-card" style={{ overflow: "visible" }}>
          <div className="card-top-line"></div>

          <div className="section-header">
            <div>
              <div className="small-label">START ANALYSIS</div>
              <h2>Analyze an Interaction</h2>
              <p>Choose an input mode to provide the drug and food information.</p>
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
              className={`mode-button ${inputMode === "text" ? "active" : ""}`}
              onClick={() => {
                setInputMode("text");
                setError("");
              }}
            >
              <span>Text Input</span>
              <small>Enter names</small>
            </button>

            <button
              type="button"
              className={`mode-button ${inputMode === "image" ? "active" : ""}`}
              onClick={() => {
                setInputMode("image");
                setError("");
              }}
            >
              <span>Image Input</span>
              <small>Upload images</small>
            </button>
          </div>

          {/* =================================================
              TEXT MODE
          ================================================= */}
          {inputMode === "text" && (
            <>
              <div className="input-grid" style={{ overflow: "visible" }}>
                {/* DRUG */}
                <div className="input-box" style={{ overflow: "visible" }}>
                  <div className="input-label">
                    <div className="input-icon drug-icon">
                      <Pill size={22} />
                    </div>
                    <div>
                      <span>DRUG NAME</span>
                      <strong>Medicine</strong>
                    </div>
                  </div>

                  <AutocompleteInput
                    placeholder="e.g. Fenofibrate"
                    value={drug}
                    onChange={setDrug}
                    options={drugOptions}
                    onEnter={predictInteraction}
                  />
                </div>

                {/* FOOD */}
                <div className="input-box" style={{ overflow: "visible" }}>
                  <div className="input-label">
                    <div className="input-icon food-icon">
                      <Apple size={22} />
                    </div>
                    <div>
                      <span>FOOD NAME</span>
                      <strong>Food</strong>
                    </div>
                  </div>

                  <AutocompleteInput
                    placeholder="e.g. Strawberry"
                    value={food}
                    onChange={setFood}
                    options={foodOptions}
                    onEnter={predictInteraction}
                  />
                </div>
              </div>

              <button
                type="button"
                className="predict-button"
                onClick={predictInteraction}
                disabled={loading}
              >
                {loading ? (
                  <>
                    <Loader2 size={19} className="spin" />
                    Analyzing...
                  </>
                ) : (
                  <>
                    Predict Interaction
                    <ArrowRight size={19} />
                  </>
                )}
              </button>

              <div className="secure-note">
                <ShieldCheck size={13} />
                Research prototype • Explainable machine learning
              </div>
            </>
          )}

          {/* =================================================
              IMAGE MODE (SUPPORTS BOTH OR SINGLE IMAGE + TEXT)
          ================================================= */}
          {inputMode === "image" && (
            <div className="image-input-section">
              <div className="image-type-section">
                <div className="image-section-title">
                  <span>IMAGE INPUT</span>
                  <strong>Upload both images, or upload one image and type the other</strong>
                </div>
              </div>

              <div className="both-images-section">
                <div className="both-image-grid">
                  {/* FOOD IMAGE */}
                  <div>
                    <div className="image-section-title">
                      <span>FOOD</span>
                      <strong>Food Image</strong>
                    </div>

                    {!foodImage ? (
                      <label className="image-upload-area">
                        <input
                          ref={foodInputRef}
                          type="file"
                          accept="image/*"
                          onChange={(e) => handleImageUpload(e, "food")}
                        />
                        <div className="upload-icon">
                          <Apple size={22} />
                        </div>
                        <strong>Upload Food Image</strong>
                        <span>JPG, PNG or WEBP</span>
                      </label>
                    ) : (
                      <div className="image-upload-area">
                        <div className="image-preview-container">
                          <img
                            src={foodImage.url}
                            alt="Uploaded food"
                            className="image-preview"
                          />
                          <div className="image-preview-info">
                            <strong>{foodImage.name}</strong>
                            <span>Food image uploaded</span>
                            <button
                              type="button"
                              onClick={() => removeImage("food")}
                            >
                              Remove image
                            </button>
                          </div>
                        </div>
                      </div>
                    )}

                    {/* OPTIONAL TEXT FALLBACK WHEN FOOD IMAGE IS NOT UPLOADED */}
                    {!foodImage && drugImage && (
                      <div style={{ marginTop: "10px" }}>
                        <AutocompleteInput
                          placeholder="Or type food name (e.g. Spinach)"
                          value={food}
                          onChange={setFood}
                          options={foodOptions}
                          style={{
                            width: "100%",
                            padding: "10px 12px",
                            borderRadius: "10px",
                            border: "1px solid rgba(148, 163, 184, 0.35)",
                            background: "rgba(255, 255, 255, 0.05)",
                            color: "inherit",
                            fontSize: "13px",
                          }}
                        />
                      </div>
                    )}
                  </div>

                  {/* DRUG IMAGE */}
                  <div>
                    <div className="image-section-title">
                      <span>DRUG</span>
                      <strong>Drug Image</strong>
                    </div>

                    {!drugImage ? (
                      <label className="image-upload-area">
                        <input
                          ref={drugInputRef}
                          type="file"
                          accept="image/*"
                          onChange={(e) => handleImageUpload(e, "drug")}
                        />
                        <div className="upload-icon">
                          <Pill size={22} />
                        </div>
                        <strong>Upload Drug Image</strong>
                        <span>JPG, PNG or WEBP</span>
                      </label>
                    ) : (
                      <div className="image-upload-area">
                        <div className="image-preview-container">
                          <img
                            src={drugImage.url}
                            alt="Uploaded drug"
                            className="image-preview"
                          />
                          <div className="image-preview-info">
                            <strong>{drugImage.name}</strong>
                            <span>Drug image uploaded</span>
                            <button
                              type="button"
                              onClick={() => removeImage("drug")}
                            >
                              Remove image
                            </button>
                          </div>
                        </div>
                      </div>
                    )}

                    {/* OPTIONAL TEXT FALLBACK WHEN DRUG IMAGE IS NOT UPLOADED */}
                    {!drugImage && foodImage && (
                      <div style={{ marginTop: "10px" }}>
                        <AutocompleteInput
                          placeholder="Or type drug name (e.g. Lisinopril)"
                          value={drug}
                          onChange={setDrug}
                          options={drugOptions}
                          style={{
                            width: "100%",
                            padding: "10px 12px",
                            borderRadius: "10px",
                            border: "1px solid rgba(148, 163, 184, 0.35)",
                            background: "rgba(255, 255, 255, 0.05)",
                            color: "inherit",
                            fontSize: "13px",
                          }}
                        />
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
                    <Loader2 size={19} className="spin" />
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
                Supports dual-image upload or single image + text input.
              </div>
            </div>
          )}

          {/* =================================================
              ERROR
          ================================================= */}
          {error && (
            <div className="error-card">
              <div className="error-icon">
                <AlertTriangle size={18} />
              </div>
              <div>
                <strong>Prediction Error</strong>
                <p>{error}</p>
              </div>
            </div>
          )}
        </section>

        {/* ===================================================
            RESULTS
        =================================================== */}
        {result && (
          <section className="results-section">
            {/* =================================================
                DETECTED INPUT & TOP-3 CLIP CANDIDATES
            ================================================= */}
            {(result.detected_food ||
              result.detected_drug ||
              (result.matched_drug &&
                result.matched_drug.toLowerCase() !== result.drug?.toLowerCase())) && (
              <div className="detected-input-card">
                <div>
                  <span>DETECTED &amp; RESOLVED INPUT</span>

                  {result.detected_food && (
                    <p>
                      <Apple size={16} />
                      Food: <strong>{result.detected_food}</strong>
                    </p>
                  )}

                  {(result.detected_drug || result.matched_drug) && (
                    <p>
                      <Pill size={16} />
                      Drug: <strong>{result.detected_drug || result.matched_drug}</strong>
                      {result.matched_drug &&
                        result.drug &&
                        result.matched_drug.toLowerCase() !== result.drug.toLowerCase() && (
                          <span style={{ fontSize: "12px", opacity: 0.75, marginLeft: "6px" }}>
                            (resolved from "{result.drug}")
                          </span>
                        )}
                    </p>
                  )}

                  {/* TOP-3 CLIP CANDIDATES */}
                  {result.recognition_candidates &&
                    result.recognition_candidates.length > 0 && (
                      <div
                        style={{
                          display: "flex",
                          flexWrap: "wrap",
                          gap: "6px",
                          marginTop: "8px",
                        }}
                      >
                        <span style={{ fontSize: "11px", opacity: 0.75, alignSelf: "center" }}>
                          CLIP Top-3:
                        </span>
                        {result.recognition_candidates.slice(0, 3).map((cand, i) => (
                          <span
                            key={i}
                            style={{
                              fontSize: "11px",
                              padding: "2px 8px",
                              borderRadius: "999px",
                              border: "1px solid rgba(148, 163, 184, 0.35)",
                              background:
                                i === 0
                                  ? "rgba(16, 185, 129, 0.14)"
                                  : "rgba(255, 255, 255, 0.05)",
                            }}
                          >
                            #{i + 1} {cand.food} ({Number(cand.match_score).toFixed(1)}%)
                          </span>
                        ))}
                      </div>
                    )}
                </div>

                {result.recognition_confidence !== undefined && (
                  <div className="recognition-confidence">
                    <span>FOOD RECOGNITION</span>
                    <strong>{Number(result.recognition_confidence).toFixed(2)}%</strong>
                  </div>
                )}
              </div>
            )}

            {/* =================================================
                OVERALL RESULT
            ================================================= */}
            <div className={`overall-result ${getOverallClass()}`}>
              <div className="overall-icon">{getOverallIcon()}</div>

              <div>
                <span>OVERALL PREDICTION</span>
                <h2>{result.overall_prediction}</h2>
                <p>
                  Based on the predictions across the detected food constituent(s)
                  with <strong>{result.matched_drug || result.drug}</strong>.
                </p>
              </div>
            </div>

            {/* =================================================
                STATISTICS
            ================================================= */}
            <div className="result-stats">
              <div className="stat-card">
                <span>FOOD COMPOUNDS</span>
                <strong>{result.number_of_compounds}</strong>
              </div>

              <div className="stat-card">
                <span>POSITIVE</span>
                <strong>{result.positive_count}</strong>
              </div>

              <div className="stat-card">
                <span>NEGATIVE</span>
                <strong>{result.negative_count}</strong>
              </div>
            </div>

            {/* =================================================
                COMPOUND RESULTS
            ================================================= */}
            <div className="compound-results">
              <div className="results-heading">
                <div>
                  <span>DETAILED ANALYSIS</span>
                  <h3>Compound-wise Predictions</h3>
                </div>
              </div>

              {result.results?.map((item, index) => {
                const isPositive = Number(item.prediction) === 1;

                return (
                  <div className="compound-card" key={index}>
                    {/* --------------------------------------
                        HEADER
                    -------------------------------------- */}
                    <div className="compound-header">
                      <div>
                        <span>FOOD COMPOUND</span>
                        <h4>{item.food_compound}</h4>
                      </div>

                      <div
                        className={`prediction-pill ${
                          isPositive ? "positive" : "negative"
                        }`}
                      >
                        {isPositive ? "Positive Interaction" : "Negative Interaction"}
                      </div>
                    </div>

                    {/* --------------------------------------
                        2D RDKIT MOLECULAR STRUCTURES + SMILES
                    -------------------------------------- */}
                    {(item.food_image_b64 || item.drug_image_b64) && (
                      <div
                        style={{
                          display: "grid",
                          gridTemplateColumns: "repeat(auto-fit, minmax(190px, 1fr))",
                          gap: "12px",
                          margin: "12px 0",
                        }}
                      >
                        {item.food_image_b64 && (
                          <div
                            style={{
                              background: "#ffffff",
                              color: "#0f172a",
                              borderRadius: "10px",
                              padding: "10px",
                              textAlign: "center",
                              border: "1px solid #e2e8f0",
                            }}
                          >
                            <img
                              src={`data:image/png;base64,${item.food_image_b64}`}
                              alt={item.food_compound}
                              style={{
                                width: "100%",
                                maxWidth: "180px",
                                height: "auto",
                                margin: "0 auto",
                                display: "block",
                              }}
                            />
                            <div style={{ fontSize: "11px", fontWeight: 700, marginTop: "4px" }}>
                              {item.food_compound} (Food)
                            </div>
                            {item.food_smiles && (
                              <div
                                title={item.food_smiles}
                                style={{
                                  fontSize: "10px",
                                  fontFamily: "monospace",
                                  color: "#475569",
                                  marginTop: "4px",
                                  wordBreak: "break-all",
                                  userSelect: "all",
                                }}
                              >
                                SMILES: {item.food_smiles}
                              </div>
                            )}
                          </div>
                        )}

                        {item.drug_image_b64 && (
                          <div
                            style={{
                              background: "#ffffff",
                              color: "#0f172a",
                              borderRadius: "10px",
                              padding: "10px",
                              textAlign: "center",
                              border: "1px solid #e2e8f0",
                            }}
                          >
                            <img
                              src={`data:image/png;base64,${item.drug_image_b64}`}
                              alt={result.matched_drug || result.drug}
                              style={{
                                width: "100%",
                                maxWidth: "180px",
                                height: "auto",
                                margin: "0 auto",
                                display: "block",
                              }}
                            />
                            <div style={{ fontSize: "11px", fontWeight: 700, marginTop: "4px" }}>
                              {result.matched_drug || result.drug} (Drug)
                            </div>
                            {item.drug_smiles && (
                              <div
                                title={item.drug_smiles}
                                style={{
                                  fontSize: "10px",
                                  fontFamily: "monospace",
                                  color: "#475569",
                                  marginTop: "4px",
                                  wordBreak: "break-all",
                                  userSelect: "all",
                                }}
                              >
                                SMILES: {item.drug_smiles}
                              </div>
                            )}
                          </div>
                        )}
                      </div>
                    )}

                    {/* --------------------------------------
                        PROBABILITIES
                    -------------------------------------- */}
                    <div className="probability-grid">
                      <div>
                        <span>Positive Probability</span>
                        <strong>
                          {(Number(item.positive_probability) * 100).toFixed(2)}%
                        </strong>
                      </div>

                      <div>
                        <span>Negative Probability</span>
                        <strong>
                          {(Number(item.negative_probability) * 100).toFixed(2)}%
                        </strong>
                      </div>
                    </div>

                    {/* --------------------------------------
                        SHAP
                    -------------------------------------- */}
                    {item.shap && item.shap.length > 0 && (
                      <details className="shap-details">
                        <summary>
                          <Sparkles size={16} />
                          View SHAP Explanation
                        </summary>

                        <div className="shap-explanation-intro">
                          <strong>Factors influencing the model prediction</strong>
                          <p>
                            Each feature corresponds to a{" "}
                            <strong>2,048-bit RDKit Morgan circular substructure (radius = 2)</strong>{" "}
                            encoded from the SMILES graph. Positive values push toward an interaction;
                            negative values push against it.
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
                              ? `${
                                  featureMatch[1].toLowerCase() === "drug"
                                    ? "Drug"
                                    : "Food"
                                } Morgan Bit #${featureMatch[2]}`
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
                                      width: `${
                                        (Math.abs(shapValue) / maxShapValue) * 50
                                      }%`,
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
                          <span>
                            <i className="shap-legend-negative" /> Decreases model output
                          </span>
                          <span>
                            <i className="shap-legend-positive" /> Increases model output
                          </span>
                        </div>

                        <p className="shap-note">
                          Morgan bit indices identify circular atomic environments (ECFP4)
                          in the SMILES structure. The chart shows XGBoost feature
                          contributions, not clinical dosage severity.
                        </p>
                      </details>
                    )}
                  </div>
                );
              })}
            </div>

            {/* =================================================
                DISCLAIMER
            ================================================= */}
            <div className="disclaimer-card">
              <Info size={18} />
              <div>
                <strong>Research Prototype</strong>
                <p>
                  This prediction is generated by a machine-learning model and should
                  not be used as a substitute for professional medical advice.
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