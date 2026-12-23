-- Black Waltz 3 (3-105C): EX BURST When Black Waltz 3 enters the field,
-- choose 1 Forward opponent controls. Until of the end of turn, it loses
-- 1000 power for each card in your hand.
local function waltz(ctx)
    local target = ctx:choose_target({ kind = "Forward", scope = "opponent" })
    local cards = ctx:hand_count("mine")
    if target and cards > 0 then target:gain_power(-1000 * cards) end
end
return { on_enter = waltz, on_ex_burst = waltz }
