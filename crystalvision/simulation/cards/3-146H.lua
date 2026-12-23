-- Minerva (3-146H): At the beginning of your Main Phase 1, select 1 of the 3
-- following actions. "All the Forwards you control gain +3000 power until
-- the end of the turn." "All Characters opponent controls lose their
-- abilities until the end of the turn." "Draw 1 card."
return {
    on_main_phase_1_start = function(ctx)
        -- The mode is selected as the ability goes on the stack (CR 11.8.10).
        local mode = ctx:select_mode({
            "All the Forwards you control gain +3000 power until the end of the turn.",
            "All Characters opponent controls lose their abilities until the end of the turn.",
            "Draw 1 card.",
        })
        if mode == 1 then
            for _, forward in ipairs(ctx:all_matching({ kind = "Forward", scope = "mine", snapshot = true })) do
                forward:gain_power(3000)
            end
        elseif mode == 2 then
            for _, character in ipairs(ctx:all_matching({ scope = "opponent", snapshot = true })) do
                character:suppress_abilities()
            end
        else
            ctx:draw_cards("mine", 1)
        end
    end,
}
