-- Shadow Lord (4-148L): Brave (printed). When Shadow Lord enters the field,
-- break all the Forwards of cost 2 or less.
-- BLOCKED (not scripted): When a Forward opponent controls is put from the
-- field into the Break Zone, choose 1 Forward opponent controls. Deal it 2000
-- damage. Leave-field observers only see their own controller's cards.
return {
    on_enter = function(ctx)
        for _, forward in ipairs(ctx:all_matching({ kind = "Forward", max_cost = 2 })) do
            forward:destroy()
        end
    end,
}
