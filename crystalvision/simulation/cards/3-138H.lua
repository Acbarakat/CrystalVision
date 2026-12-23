-- Ceodore (3-138H): When one of your Water Characters other than Ceodore
-- enters the field, choose 1 Forward you control. Select 1 from the
-- following. "It gains +1000 power until the end of the turn." "It gains
-- First Strike until the end of the turn." "It gains Brave until the end of
-- the turn."
return {
    character_enter_filter = { scope = "mine", element = "Water", exclude_self = true },
    on_character_enter = function(ctx)
        local target = ctx:choose_target({ kind = "Forward", scope = "mine" })
        local mode = ctx:select_mode({
            "It gains +1000 power until the end of the turn.",
            "It gains First Strike until the end of the turn.",
            "It gains Brave until the end of the turn.",
        })
        if not target then return end
        if mode == 1 then
            target:gain_power(1000)
        elseif mode == 2 then
            target:grant_keyword("First Strike")
        else
            target:grant_keyword("Brave")
        end
    end,
}
