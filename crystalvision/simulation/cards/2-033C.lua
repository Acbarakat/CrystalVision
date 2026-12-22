-- Black Mage (Ice): Put Black Mage into the Break Zone: No Forward of cost 3
-- or less can attack this turn (the Forwards on the field as it resolves).
return {
    activated = {
        discard_source = true,
        on_resolve = function(ctx)
            for _, forward in ipairs(ctx:all_matching({ kind = "Forward", max_cost = 3 })) do
                forward:grant_keyword("Cannot Attack")
            end
        end,
    },
}
