-- Ifrit (20-003H): Select 1 of the 2 following actions. If you control 5 or
-- more Fire Characters, select up to 2 of the 2 following actions instead.
-- "Choose 1 Forward. Deal it 5000 damage."
-- "Choose 1 Forward. Deal it 5000 damage."
local FORWARD = { kind = "Forward" }
return {
    on_play = function(ctx)
        -- How many actions is selected (and declared) as the Summon is cast.
        local labels = { "Choose 1 Forward. Deal it 5000 damage." }
        if ctx:count({ scope = "mine", element = "Fire" }) >= 5 then
            labels = { "Both actions", "One action" }
        end
        local mode = ctx:select_mode(labels)
        local hits = (#labels == 2 and mode == 1) and 2 or 1
        local targets = {}
        for i = 1, hits do targets[i] = ctx:choose_target(FORWARD) end
        for i = 1, hits do
            if targets[i] then targets[i]:deal_damage(5000) end
        end
    end,
}
