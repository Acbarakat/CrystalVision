-- Black Waltz 2 (3-015R): EX BURST When Black Waltz 2 enters the field,
-- choose 1 Forward opponent controls. Deal it 3000 damage and 1000 more
-- damage for each card in your opponent's hand.
local function waltz(ctx)
    local target = ctx:choose_target({ kind = "Forward", scope = "opponent" })
    if target then target:deal_damage(3000 + 1000 * ctx:hand_count("opponent")) end
end
return { on_enter = waltz, on_ex_burst = waltz }
